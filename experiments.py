#!/usr/bin/env python3
"""Run csma-v3, find two empirical boundaries, write tables and three figures."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

from scipy.stats import t as student
from scipy.stats import beta

METRICS = ("loss", "retries", "q_mean", "q_max", "util")


def atomic_text(path, content):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    temporary.replace(path)


def run_number(n, rep):
    if rep < 1000000:
        return n * 1000000 + rep + 1
    # Preserve every historical identity; extend beyond a million repetitions
    # without overlapping the historical namespace or another point.
    j = rep - 1000000
    total = n + j
    value = 2**40 + total * (total + 1) // 2 + j
    # A stream spans 2**127 states, a substream 2**76: keep run < 2**51.
    if value >= 2**51:
        raise ValueError("ns-3 independent substream namespace exhausted")
    return value


def interval(rows, metric, tail):
    values = [r[metric] for r in rows]
    mean = statistics.mean(values)
    # All-zero samples are not evidence of a zero population mean.
    if mean == 0:
        return dict(mean=0.0, half=None, low=None, high=None, relative=None, ok=True)
    half = float(student.isf(tail / 2, len(values) - 1)) * statistics.stdev(values) / math.sqrt(len(values))
    return dict(mean=mean, half=half, low=max(0, mean - half), high=mean + half,
                relative=half / mean, ok=half / mean <= 0.05)


class Study:
    def __init__(self, args):
        self.args = args
        self.loss_trials = getattr(args, "loss_trials", 128)
        self.out = args.out.resolve()
        self.out.mkdir(parents=True, exist_ok=True)
        self.lock = (self.out / ".experiments.lock").open("a")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Another experiment process is already writing this output directory")
        if args.binary:
            self.binary = args.binary.resolve()
            version = "user-supplied binary"
        else:
            root = args.ns3.resolve()
            candidates = [p for p in (root / "build" / "scratch").rglob("*csma-v3*")
                          if p.is_file() and os.access(p, os.X_OK)]
            if len(candidates) != 1:
                raise ValueError("Build scratch/csma-v3.cc first, or specify --binary explicitly")
            self.binary = candidates[0]
            version = (root / "VERSION").read_text().strip() if (root / "VERSION").exists() else "unknown"
        if not self.binary.is_file() or not os.access(self.binary, os.X_OK):
            raise ValueError(f"Executable not found: {self.binary}")
        self.cache = {}
        self.summaries = {}
        self.point_roles = {}
        self.raw = self.out / "raw.jsonl"
        # Prevent accidentally mixing builds or random streams on restart.
        config = dict(type="config", binary_sha256=hashlib.sha256(self.binary.read_bytes()).hexdigest(),
                      model_sha256=hashlib.sha256(Path(__file__).with_name("csma-v3.cc").read_bytes()).hexdigest(),
                      seed=args.seed, ns3_version=version)
        if self.raw.exists():
            with self.raw.open() as f:
                saved_config = json.loads(next(f))
                if args.binary:
                    config["ns3_version"] = saved_config["ns3_version"]
                    version = saved_config["ns3_version"]
                if saved_config != config:
                    raise ValueError("Existing raw.jsonl belongs to another build/seed; use another --out")
                for number, line in enumerate(f, 2):
                    row = json.loads(line)
                    key = (row["dist"], row["alpha"], row["n"], row["phase"])
                    group = self.cache.setdefault(key, [])
                    expected_seed = args.seed + 2 * ((0 if row["dist"] == "exp" else 1) * 3
                                                    + [10, 50, 100].index(row["alpha"]))
                    expected_seed += row["phase"] == "measure"
                    if row["run"] != run_number(row["n"], len(group)) or row["seed"] != expected_seed:
                        raise ValueError(f"Duplicate, missing or misidentified record at line {number}")
                    group.append(row)
        else:
            self.raw.write_text(json.dumps(config) + "\n")
        self.version = version
        self.looks = []
        count = args.min_runs
        while args.max_runs and count < args.max_runs:
            self.looks.append(count)
            count *= 2
        if args.max_runs:
            self.looks.append(args.max_runs)
        # Bonferroni over all planned looks and five means at a fixed N.
        # This avoids silently treating repeatedly inspected 99% t intervals
        # as a fixed-sample procedure. Coverage remains a CLT/t approximation.
        self.tail = 0.01 / (max(1, len(self.looks)) * len(METRICS))
        self.environment = os.environ.copy()
        library_dir = self.binary.parent.parent / "lib"
        if library_dir.is_dir():
            self.environment["LD_LIBRARY_PATH"] = str(library_dir) + os.pathsep + self.environment.get("LD_LIBRARY_PATH", "")
        self.started = time.monotonic()
        self.last_plotted = self.started - 60
        self.loaded_records = sum(map(len, self.cache.values()))
        recovery = self.out / "recovery.json"
        self.recovered = json.loads(recovery.read_text())["records_recovered"] if recovery.exists() else self.loaded_records

    def tail_at(self, count):
        if not self.args.refine:
            return self.tail
        # Summable error spending over an unlimited sequence of doubling looks.
        # Sum 1/((j+1)*(j+2)) = 1. No finite replication budget is required.
        j = max(0, math.ceil(math.log2(max(count, self.args.min_runs) / self.args.min_runs)))
        return 0.01 / (len(METRICS) * (j + 1) * (j + 2))

    def summarize(self, dist, alpha, n):
        rows = self.cache[(dist, alpha, n, "measure")]
        ci = {m: interval(rows, m, self.tail_at(len(rows))) for m in METRICS}
        r = ci["retries"]
        resolved = r["mean"] == 0 or r["high"] <= 2 or r["low"] > 2
        precise = all(ci[m]["ok"] for m in METRICS if m != "q_max")
        summary = dict(dist=dist, alpha=alpha, n=n, runs=len(rows), ci=ci,
                       lost=sum(r["lost"] for r in rows), generated=sum(r["generated"] for r in rows),
                       loss_runs=sum(r["lost"] > 0 for r in rows), q_max_observed=max(r["q_max"] for r in rows),
                       precise=precise, retries_resolved=resolved,
                       zero_metrics=[m for m in METRICS if ci[m]["mean"] == 0],
                       interval_tail=self.tail_at(len(rows)))
        summary["loss_zero_upper"] = (-math.expm1(math.log(self.tail_at(len(rows))) / len(rows))
                                       if summary["lost"] == 0 else None)
        quotient, remainder = divmod(len(rows), self.args.min_runs)
        summary["planned_look"] = (quotient > 0 and remainder == 0 and quotient & (quotient - 1) == 0)
        prefix = rows[:self.loss_trials]
        hits = sum(r["lost"] > 0 for r in prefix)
        summary["fixed_loss"] = dict(runs=len(prefix), complete=len(prefix) == self.loss_trials,
            lost=sum(r["lost"] for r in prefix), generated=sum(r["generated"] for r in prefix),
            loss_runs=hits, ci=interval(prefix, "loss", 0.01),
            run_probability_upper_99=float(beta.ppf(0.99, hits + 1, len(prefix) - hits))
                                     if hits < len(prefix) else 1.0)
        summary["other_means_precise"] = all(ci[m]["ok"] for m in ("retries", "q_mean", "util"))
        self.summaries[(dist, alpha, n)] = summary
        return summary

    def sample(self, dist, alpha, n, phase, count):
        key = (dist, alpha, n, phase)
        rows = self.cache.setdefault(key, [])
        if count > len(rows) and (self.out / "finalized.json").exists():
            raise ValueError("Measurements are finalized; no new simulations are allowed. Use --report-only")
        if phase == "measure" and self.args.max_runs and len(rows) > self.args.max_runs:
            raise ValueError("--max-runs is smaller than the cached sample; do not discard observations")
        def simulate(rep):
            # Separate streams for scenarios, pilot/measurement and replications.
            seed = self.args.seed + 2 * ((0 if dist == "exp" else 1) * 3 + [10, 50, 100].index(alpha))
            seed += phase == "measure"
            run = run_number(n, rep)
            command = [str(self.binary), f"--n={n}", f"--alpha={alpha}", f"--dist={dist}",
                       f"--seed={seed}", f"--run={run}"]
            started = time.monotonic()
            result = subprocess.run(command, capture_output=True, text=True, timeout=self.args.timeout,
                                    env=self.environment)
            if result.returncode:
                raise RuntimeError(f"{' '.join(command)}\n{result.stdout}\n{result.stderr}")
            records = [json.loads(line) for line in result.stdout.splitlines() if line.startswith('{')]
            if len(records) != 1:
                raise RuntimeError(f"Expected one JSON record, got: {result.stdout}")
            row = records[0]
            if (row["n"], row["alpha"], row["dist"], row["seed"], row["run"]) != (n, alpha, dist, seed, run):
                raise RuntimeError("Wrong run identity in model output")
            if (row["generated"] != row["lost"] + row["tx_end"] or
                    row["lost"] != row["queue_drops"] + row["phy_drops"] or
                    row["admitted"] != row["generated"] - row["queue_drops"] or
                    row["unfinished_at_10"] < row["queued_at_10"] or
                    not 0 <= row["util"] <= 1 or not 0 <= row["q_max"] <= 20):
                raise RuntimeError("Model balance/range check failed")
            if any(not math.isfinite(row[m]) or row[m] < 0 for m in METRICS):
                raise RuntimeError("Non-finite/negative model statistic")
            row["phase"] = phase
            row["wall_s"] = time.monotonic() - started
            return row

        if len(rows) < count:
            # Keep seed/run identities and file order independent of worker count.
            with ThreadPoolExecutor(max_workers=self.args.jobs) as pool, self.raw.open("a") as f:
                while len(rows) < count:
                    if (self.out / "stop-requested").exists():
                        break
                    end = min(count, len(rows) + 2 * self.args.jobs)
                    for row in pool.map(simulate, range(len(rows), end)):
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                        f.flush()
                        rows.append(row)
                        if len(rows) % 32 == 0:
                            os.fsync(f.fileno())
                            if self.args.refine:
                                atomic_text(self.out / "active.json", json.dumps(dict(
                                    dist=dist, alpha=alpha, n=n, phase=phase, saved_runs=len(rows),
                                    target_runs=count, records=sum(map(len, self.cache.values())),
                                    updated_at=datetime.now(timezone.utc).isoformat(), pid=os.getpid()), indent=2) + "\n")
                        if len(rows) % 128 == 0:
                            print(f"  {phase}: {dist}, alpha={alpha}, N={n}, runs={len(rows)}", flush=True)
                os.fsync(f.fileno())
        return rows

    def measure(self, dist, alpha, n):
        key = (dist, alpha, n)
        if key in self.summaries:
            return self.summaries[key]
        existing = len(self.cache.get((*key, "measure"), []))
        for count in self.looks:
            if count < existing:
                continue
            rows = self.sample(dist, alpha, n, "measure", count)
            ci = {m: interval(rows, m, self.tail) for m in METRICS}
            r = ci["retries"]
            resolved = r["mean"] == 0 or r["high"] <= 2 or r["low"] > 2
            # The assignment requests an observed maximum, not its population mean.
            precise = all(ci[m]["ok"] for m in METRICS if m != "q_max")
            if precise and resolved:
                break
        summary = self.summarize(dist, alpha, n)
        print(f"{dist:7} alpha={alpha:3} N={n:5} R={len(rows):4} "
              f"loss={ci['loss']['mean']:.5g} retry={r['mean']:.5g} "
              f"precision={'OK' if precise else 'NOT MET'}", flush=True)
        return summary

    def predicate(self, dist, alpha, kind, phase):
        def evaluate(n):
            if phase == "pilot":
                rows = self.sample(dist, alpha, n, phase, self.args.search_runs)
                return (all(r["lost"] == 0 for r in rows) if kind == "loss" else
                        statistics.mean(r["retries"] for r in rows) <= 2)
            s = self.measure(dist, alpha, n)
            if kind == "loss":
                return s["lost"] == 0
            r = s["ci"]["retries"]
            if r["mean"] == 0 or r["high"] <= 2:
                return True
            if r["low"] > 2:
                return False
            return None  # CI straddles 2: no invented boundary decision.
        return evaluate

    def boundary(self, evaluate, start):
        # Geometric bracketing followed by integer bisection; no full scan.
        # Monotonicity is a working assumption, checked at the sampled N later.
        if evaluate(1) is not True:
            return dict(n=None, next_n=1, status="no_lower_bound")
        low = 1
        high = max(2, min(start, self.args.max_n))
        while True:
            verdict = evaluate(high)
            if verdict is None:
                return dict(n=low, next_n=high, status="uncertain")
            if not verdict:
                break
            low = high
            if high == self.args.max_n:
                return dict(n=low, next_n=None, status="max_n_reached")
            high = min(self.args.max_n, high * 2)
        while high - low > 1:
            mid = (low + high) // 2
            verdict = evaluate(mid)
            if verdict is None:
                return dict(n=low, next_n=high, status="uncertain")
            if verdict:
                low = mid
            else:
                high = mid
        return dict(n=low, next_n=high, status="adjacent_checked")

    def run_case(self, dist, alpha):
        boundaries = {}
        for kind in ("loss", "retries"):
            pilot = self.boundary(self.predicate(dist, alpha, kind, "pilot"), 4)
            guess = pilot["n"] or 2
            boundaries[kind] = self.boundary(self.predicate(dist, alpha, kind, "measure"), guess)
        # A small set of plot points, plus neighbours and upper-side checks.
        points = {1}
        for b in boundaries.values():
            if b["n"]:
                n = b["n"]
                points.update(max(1, min(self.args.max_n, round(n * factor)))
                              for factor in (0.25, 0.5, 0.75, 1.25, 1.5, 2))
                points.update(k for k in range(n - 2, n + 3) if 1 <= k <= self.args.max_n)
        for n in sorted(points):
            self.measure(dist, alpha, n)
        for kind, b in boundaries.items():
            evaluate = self.predicate(dist, alpha, kind, "measure")
            tested = sorted(n for d, a, n in self.summaries if (d, a) == (dist, alpha))
            rejected = False
            for n in tested:
                verdict = evaluate(n)
                if verdict is False:
                    rejected = True
                elif verdict is True and rejected:
                    b["status"] = "nonmonotone_observed"
            if b["status"] == "adjacent_checked":
                if not all(self.measure(dist, alpha, k)["precise"] for k in (b["n"], b["next_n"])):
                    b["status"] = "precision_not_met"
        # Report the largest tested loss-free N, including a noisy reversal.
        measured = [s for (d, a, _), s in self.summaries.items() if (d, a) == (dist, alpha)]
        loss_free = [s["n"] for s in measured if s["lost"] == 0]
        if loss_free:
            boundaries["loss"]["n"] = max(loss_free)
            upper = [s["n"] for s in measured if s["n"] > max(loss_free) and s["lost"] > 0]
            boundaries["loss"]["next_n"] = min(upper) if upper else None
        return dict(dist=dist, alpha=alpha, **boundaries)

    def cached_cases(self):
        def decision(s):
            return s.get("decision_ci", s["ci"])["retries"]
        cases = []
        for alpha in self.args.alphas:
            for dist in self.args.distributions:
                points = sorted((s for (d, a, _), s in self.summaries.items()
                                 if (d, a) == (dist, alpha)), key=lambda s: s["n"])
                fixed = [s for s in points if s["fixed_loss"]["complete"]]
                free = [s for s in fixed if not s["fixed_loss"]["lost"]]
                positive = [s for s in fixed if s["fixed_loss"]["lost"]]
                n = max((s["n"] for s in free), default=None)
                right = min((s["n"] for s in positive if n is None or s["n"] > n), default=None)
                status = "adjacent_checked" if n is not None and right == n + 1 else "uncertain"
                if n is not None and any(s["n"] < n for s in positive):
                    status = "nonmonotone_observed"
                pair = [s for s in points if s["n"] in (n, right)]
                pair_precise = (n is not None and right == n + 1
                                and self.summaries[(dist, alpha, n)]["other_means_precise"])
                if status == "adjacent_checked" and not pair_precise:
                    status = "precision_not_met"
                loss = dict(n=n, next_n=right, status=status,
                            precision_status="other_means_met" if pair_precise else "not_met",
                            trials=self.loss_trials, interpretation="fixed_prefix_empirical_only",
                            neighbour_loss_precision_required=False)
                confirmed = [s for s in points if decision(s)["mean"] == 0
                             or decision(s)["high"] <= 2]
                rejected = [s for s in points if decision(s)["low"] is not None
                            and decision(s)["low"] > 2]
                lo = max((s["n"] for s in confirmed), default=None)
                hi = min((s["n"] for s in rejected), default=None)
                estimate = max((s["n"] for s in points if s["ci"]["retries"]["mean"] <= 2), default=None)
                status = "adjacent_checked" if lo is not None and hi == lo + 1 else "uncertain"
                adjacent = status == "adjacent_checked"
                if adjacent and not self.summaries[(dist, alpha, lo)]["precise"]:
                    status = "precision_not_met"
                retries = dict(n=lo if adjacent else estimate,
                               next_n=hi, status=status, confirmed_n=lo, rejected_n=hi)
                cases.append(dict(dist=dist, alpha=alpha, loss=loss, retries=retries))
        return cases

    def checkpoint(self, targets, boundary_points, completed=False, active=None, plots=False, stopped=False):
        cases = self.cached_cases()
        self.refresh_roles(cases, targets)
        pending = [dict(dist=d, alpha=a, n=n, runs=self.summaries.get((d, a, n), {}).get("runs", 0))
                   for d, a, n in sorted(targets)
                   if self.needs_refinement((d, a, n), boundary_points)]
        records = sum(map(len, self.cache.values()))
        progress = dict(status="stopped" if stopped else "complete" if completed else "running", pid=os.getpid(),
                        updated_at=datetime.now(timezone.utc).isoformat(), active=active,
                        recovered_records=self.recovered, records=records,
                        new_records=records - self.recovered, measure_points=len(self.summaries),
                        imprecise_points=sum(not s["precise"] for s in self.summaries.values()),
                        required_imprecise_points=sum(not s["required_precision_met"] for k, s in self.summaries.items()
                                                      if s["required_precision"]),
                        point_roles=[dict(dist=d, alpha=a, n=n, roles=sorted(roles))
                                     for (d, a, n), roles in sorted(self.point_roles.items())],
                        pending_points=pending, targets=[list(k) for k in sorted(targets)],
                        boundary_points=[list(k) for k in sorted(boundary_points)],
                        max_runs=self.args.max_runs or None, confidence=0.99,
                        loss_protocol=dict(trials=self.loss_trials, phase="measure", selection="first fixed prefix only",
                            additional_runs="retained; never change the loss threshold"),
                        precision_scope="fixed-prefix loss decision; other means at fixed loss N; all nonzero means and adjacent CI at retries threshold",
                        interval_method="t/CLT, summable error spending across doubling looks and five means",
                        cases=cases, elapsed_s=time.monotonic() - self.started)
        atomic_text(self.out / "progress.json", json.dumps(progress, ensure_ascii=False, indent=2) + "\n")
        self.write_results(cases, plots=plots)
        if plots:
            self.last_plotted = time.monotonic()
        self.write_report(progress, cases)
        print(f"CHECKPOINT records={records}, points={len(self.summaries)}, "
              f"imprecise={progress['imprecise_points']}, pending={len(pending)}", flush=True)
        return cases

    def write_report(self, progress, cases):
        def value(s, m):
            c = s["ci"][m]
            if c["mean"] == 0:
                return "0, не наблюдалось"
            return f"{c['mean']:.7g} ± {c['half']:.2g}"
        rows = list(self.summaries.values())
        phase_counts = {phase: sum(len(v) for k, v in self.cache.items() if k[3] == phase)
                        for phase in ("pilot", "measure")}
        lines = ["# Исследование общего CSMA-канала, задание 3, вариант 3", "",
                 f"Состояние на {progress['updated_at']}: **{progress['status']}**. "
                 f"Сохранено {progress['records']:,} реальных прогонов ns-3.49 "
                 f"({phase_counts['pilot']} поисковых, {phase_counts['measure']} измерительных), "
                 f"{len(rows)} измерительных точек. "
                 f"Точек с недостигнутой точностью ненулевых средних, включая диагностические: {progress['imprecise_points']}; "
                 f"из них обязательных итоговых: {progress['required_imprecise_points']}. "
                 f"точек, требующих добора: {len(progress['pending_points'])}. "
                 "Незавершённые обязательные оценки не объявляются выполненным заданием. "
                 "Неточная диагностическая точка не приравнивается к точному измерению.", "",
                 "## Постановка и определения", "",
                 "Источник требований — приложенный `lecture_zadanie3(1) (1).pdf`, страницы 6–9. "
                 "N станций, общий CSMA-канал 100 Мбит/с длиной 30 м, пакет генератора 1500 байт, "
                 "окно 10 с, очередь DropTail 20 ожидающих пакетов. "
                 "α=10, 50, 100 пакетов/с; интервалы Exp(1/α) и U(0,2/α). "
                 "Требуются два поиска: отсутствие наблюдаемых потерь и среднее число повторов ≤2; "
                 "для второго — наблюдаемый максимум очереди. "
                 "Доверительная вероятность 0,99, полная ширина ДИ 10% среднего (±5%).", "",
                 "Модель `csma-v3.cc` не изменена. Каждый источник генерирует независимо от исхода "
                 "предыдущей отправки. Коллизий нет, используется стандартный backoff ns-3. "
                 "Длина 30 м соответствует Delay=150 нс при скорости распространения 2·10⁸ м/с. "
                 "DIX добавляет Ethernet-заголовок и FCS: передаваемый кадр 1518 байт. "
                 "IP/UDP/ARP и ответного трафика нет. Первый интервал тоже случаен; "
                 "начальное состояние — пустые очереди без прогрева.", "",
                 "Пусть G — созданные пакеты, Dq — отказы очереди, Dp — сбросы при обслуживании, "
                 "A=G−Dq, K — события MacTxBackoff. По одному независимому прогону: "
                 "потери=(Dq+Dp)/G; повторы=K/A; Qср=Σ∫₀¹⁰Qᵢ(t)dt/(10N); "
                 "Qmax=maxᵢ,ₜQᵢ(t); занятость — доля объединения интервалов передачи и распространения "
                 "в [0,10). После t=10 генерация прекращается, созданная когорта дорабатывается "
                 "до передачи или действительного сброса. Остаток в t=10 не является потерей. "
                 "Доработка не входит в интегралы очереди и занятости. Обслуживаемый пакет "
                 "не входит в 20 мест очереди. Встроенные проверки обеспечивают G=Dq+Dp+TxEnd.", "",
                 "## Восстановление и воспроизводимость", "",
                 "При возобновлении найдены 18 432 записи, включая все первые 17 888. "
                 "На срезе 17 888: 149 измерительных точек; последняя запись — Exp, α=10, "
                 "N=999, run=999000032. Точка здесь — сочетание (α, закон, N); "
                 "уникальных значений N в этом срезе — 100. На срезе 17 920 добавлено N=1198; "
                 "последующие 512 записей дали всего 165 точек и частичную серию U при α=10. "
                 "Аудит и хеши префиксов: [recovery.json](results/recovery.json). "
                 "Старый `/tmp/hw3-experiments.log` не сохранился. "
                 "Ни одна исходная запись не удалена и не пересчитана моделированием.", "",
                 "Оптимизированная сборка восстановлена из существующего архива ns-3.49. "
                 "SHA-256 исполняемого файла совпал с исходным: "
                 "`082c92b9a9cabe07eaaec46feea641715acc7b64f0cb65165101e468afab5bfb`. "
                 "Хеш C++-модели совпадает с метаданными. Рабочая копия бинарного файла и библиотек "
                 "сохранена в `.runtime/`, чтобы не зависеть от очистки `/tmp`. "
                 "Seed, run, фазы и исходные счётчики записаны для каждого прогона. "
                 "Поисковые данные не входят в средние и ДИ. "
                 "Блокировка запрещает два одновременных писателя; JSONL дописывается с flush/fsync; "
                 "таблицы и контрольные точки заменяются атомарно.", "",
                 "Команда продолжения из каталога проекта:", "", "```bash",
                 f"python3 -u experiments.py --ns3 .runtime --out results --refine --loss-trials {self.loss_trials} --max-runs 0 --jobs {self.args.jobs} --timeout {self.args.timeout:g}",
                 "```", "",
                 "`--max-runs 0` снимает лимит числа повторений. "
                 "Продолжение читает raw.jsonl и progress.json и запускает следующие run, "
                 "включая поддержку более миллиона повторений без пересечения прежних seed/run. "
                 "Число рабочих процессов меняет только параллелизм.", "",
                 "## Статистическая обработка", "",
                 f"Первый порог по согласованию с пользователем фиксирован: первые {self.loss_trials} "
                 "независимых измерительных прогонов по 10 с при каждом сравниваемом N. "
                 "Выбирается наибольшее исследованное N с нулём зарегистрированных потерь в этом префиксе. "
                 "Объём одинаков для всех сравниваемых точек; поисковые прогоны не включаются. "
                 "Выбор R закреплён после восстановления данных, поэтому это ретроспективный "
                 "сравнительный срез. Проверяется целочисленная окрестность N±2. "
                 "Дополнительные прогоны не сдвигают этот порог и не удаляются. "
                 "История изменения протокола: [protocol-history.jsonl](results/protocol-history.jsonl).", "",
                 "Единица наблюдения — независимый 10-секундный прогон. "
                 "Среднее долей потерь считается по прогонам, а не как объединённая доля пакетов. "
                 "ДИ: x̄±t·s/√R; требование h/x̄≤0,05 проверяется до округления и ограничения "
                 "нижней границы нулём. Для неограниченной последовательности просмотров "
                 "R=32·2ʲ используется хвост δⱼ=0,01/[5(j+1)(j+2)]. "
                 "Сумма хвостов по просмотрам и пяти средним равна 0,01. "
                 "Совместное покрытие для фиксированного N приближённо не ниже 99%; "
                 "для редких событий t/ЦПТ-интервалы остаются приближёнными. "
                 "У частичных диагностических серий интервалы номинальные, описательные; "
                 "признак запланированного просмотра planned_look указан в CSV. "
                 "Гарантия одновременно для всех адаптивно выбранных N не утверждается. "
                 "Порог повторов подтверждается, когда верхняя граница ДИ повторов при N не выше 2, "
                 "а нижняя граница при N+1 выше 2.", "",
                 "Qmax — наблюдаемый максимум по узлам, времени и повторам; ДИ истинного максимума "
                 "не утверждается. Среднее максимумов с ДИ сохранено как диагностическая величина. "
                 "Для нулевых выборок численный t-интервал не оценивается: "
                 "отсутствие наблюдаемых потерь не доказывает нулевую вероятность. "
                 "Флаг precise относится к проверяемым ненулевым средним. "
                 "У границ выполняется целочисленный перебор. Для первого порога сравниваются "
                 f"ровно {self.loss_trials} первых прогонов. Повторы, Qср и занятость в выбранном N "
                 "уточняются отдельно по всей накопленной серии до ±5%. Потери в её дополнительной части "
                 "являются диагностическими и не запускают поиск нового «абсолютно беспотерьного» N. "
                 "Случайная немонотонность сохраняется в статусах; двоичный поиск "
                 "не служит доказательством глобального максимума.", "",
                 "## Текущие результаты", "",
                 "Первый порог относится к фиксированному префиксу, а не ко всем дополнительным наблюдениям. "
                 "Среди исследованных значений с полным префиксом выбирается максимум; "
                 "вне исследованного набора глобальный максимум не утверждается. "
                 "Это значение не означает, что все меньшие N тоже имели нулевые потери: "
                 "в конечной выборке возможны обратные переходы. "
                 "Дальняя неполная серия с уже зарегистрированной потерей не сравнивается по доле потерь, "
                 "но при любом её продолжении до R₀ она уже не может стать серией без потерь. "
                 "Все соседние точки итогового сравнения доводятся до одинакового R₀.", "",
                 "| α | Закон | N без потерь в префиксе | R₀ | N справа | Потери справа в R₀ | Статус | Точность остальных средних |",
                 "|---:|---|---:|---:|---:|---:|---|---|"]
        for c in cases:
            d, a, b = c["dist"], c["alpha"], c["loss"]
            s = self.summaries.get((d, a, b["n"]))
            right = self.summaries.get((d, a, b["next_n"]))
            lines.append(f"| {a} | {d} | {b['n']} | {s['fixed_loss']['runs'] if s else '—'} | {b['next_n']} | "
                         f"{right['fixed_loss']['lost'] if right else '—'} | {b['status']} | {b['precision_status']} |")
        lines += ["", "| α | Закон | N по повторам | R | Повторы ± h | Подтверждено N | Отклонено N | Qmax | Статус |",
                  "|---:|---|---:|---:|---|---:|---:|---:|---|"]
        for c in cases:
            d, a, b = c["dist"], c["alpha"], c["retries"]
            s = self.summaries.get((d, a, b["n"]))
            lines.append(f"| {a} | {d} | {b['n']} | {s['runs'] if s else '—'} | "
                         f"{value(s, 'retries') if s else '—'} | {b['confirmed_n']} | {b['rejected_n']} | "
                         f"{s['q_max_observed'] if s else '—'} | {b['status']} |")
        lines += ["", "Характеристики при выбранных N. Для первого критерия доля потерь относится "
                  "только к R₀; остальные характеристики — ко всем R измерениям. "
                  "Нулевое значение потерь не имеет обычной относительной погрешности.", "",
                  "| α | Закон | Критерий | N | R остальных | R потерь | Потери ± h | Повторы ± h | Qср ± h | Qmax | Занятость ± h | ±5% необходимых средних |",
                  "|---:|---|---|---:|---:|---:|---|---|---|---|---|---|"]
        for c in cases:
            for kind in ("loss", "retries"):
                s = self.summaries.get((c["dist"], c["alpha"], c[kind]["n"]))
                if s:
                    loss_runs = s["fixed_loss"]["runs"] if kind == "loss" else s["runs"]
                    loss_text = "0, не наблюдалось" if kind == "loss" else value(s, "loss")
                    met = s["other_means_precise"] if kind == "loss" else s["precise"]
                    lines.append(f"| {s['alpha']} | {s['dist']} | {kind} | {s['n']} | {s['runs']} | {loss_runs} | "
                                 + loss_text + " | " + " | ".join(value(s, m) for m in ("retries", "q_mean"))
                                 + f" | {s['q_max_observed']} | {value(s, 'util')} | {'да' if met else 'НЕТ'} |")
        lines += ["", "Дополнительные наблюдения при первом пороге; эти потери не меняют его определения:", "",
                  "| α | Закон | N | R всего | Потери в первых R₀ | Потери после R₀ | Доля потерь по всем R ± h |",
                  "|---:|---|---:|---:|---:|---:|---|"]
        for c in cases:
            s = self.summaries.get((c["dist"],c["alpha"],c["loss"]["n"]))
            if s:
                lines.append(f"| {s['alpha']} | {s['dist']} | {s['n']} | {s['runs']} | "
                             f"{s['fixed_loss']['lost']} | {s['lost']-s['fixed_loss']['lost']} | {value(s,'loss')} |")
        lines += ["", "Проверка двух сторон порога повторов:", "",
                  "| α | Закон | N слева | R | ДИ повторов слева | N справа | R | ДИ повторов справа |",
                  "|---:|---|---:|---:|---|---:|---:|---|"]
        for c in cases:
            b = c["retries"]
            left = self.summaries.get((c["dist"], c["alpha"], b["confirmed_n"]))
            right = self.summaries.get((c["dist"], c["alpha"], b["rejected_n"]))
            if left and right:
                lo, hi = left["ci"]["retries"], right["ci"]["retries"]
                lines.append(f"| {c['alpha']} | {c['dist']} | {left['n']} | {left['runs']} | "
                             f"[{lo['low']:.8g}; {lo['high']:.8g}] | {right['n']} | {right['runs']} | "
                             f"[{hi['low']:.8g}; {hi['high']:.8g}] |")
        lines += ["", "Нулевые оценки: обычная относительная погрешность не определена. "
                  "Для фиксированного первого критерия приведена односторонняя 99%-я верхняя граница u=1−0,01^(1/R₀) "
                  "для вероятности хотя бы одной потери за независимый 10-секундный прогон. "
                  "Поскольку доля потерь лежит в [0,1], это также консервативная верхняя "
                  "граница её математического ожидания. Пакеты внутри прогона независимыми "
                  "не предполагаются. Это точечная оценка неопределённости для фиксированного N; "
                  "адаптивный выбор N не даёт 99%-й совместной гарантии для найденной границы. "
                  "Интервал по N для истинного абсолютного отсутствия потерь не утверждается.", "",
                  "| α | Закон | N | R₀ без потерь | Верхняя граница вероятности потери за прогон | Уровень |",
                  "|---:|---|---:|---:|---:|---:|"]
        for c in cases:
            s = self.summaries.get((c["dist"], c["alpha"], c["loss"]["n"]))
            if s and s["fixed_loss"]["lost"] == 0:
                lines.append(f"| {c['alpha']} | {c['dist']} | {s['n']} | {s['fixed_loss']['runs']} | "
                             f"{s['fixed_loss']['run_probability_upper_99']:.6g} | 0,99 |")
        lines += ["", f"Для масштаба неопределённости: при истинной вероятности потери за прогон 0,1% "
                  f"серия из {self.loss_trials} прогонов останется без потерь с вероятностью "
                  f"{(1-0.001)**self.loss_trials:.1%}; при вероятности потери 1% — "
                  f"{(1-0.01)**self.loss_trials:.1%}. Эти примеры не являются новыми критериями допустимости.", "",
                  "Полные результаты всех точек, интервалы и относительные полуширины: "
                  "[summary.csv](results/summary.csv), [results.md](results/results.md). "
                  "Сопоставимый срез первого порога: [loss-fixed.csv](results/loss-fixed.csv). "
                  "Текущая точка и объём сохранённых данных: [active.json](results/active.json); "
                  "план продолжения: [progress.json](results/progress.json).", "",
                  "## Графики", ""]
        for a in self.args.alphas:
            lines += [f"![Четыре характеристики при α={a}](results/alpha-{a}.png)", ""]
            lines += [f"![Окрестности обеих границ при α={a}](results/boundaries-alpha-{a}.png)", ""]
        lines += ["Погрешности — текущие приближённые ДИ; нулевые выборки показаны без t-интервала. "
                  "Пунктир Qmax показывает наблюдаемый максимум. Графики обновляются после прохода "
                  "по очереди точек; таблицы — после каждого завершённого просмотра.", "",
                  "## Ограничения и выводы", "",
                  "Факт единичной потери подтверждает её наличие в выполненной серии, "
                  "но не обеспечивает относительную точность оценки редкого события. "
                  "Для промежуточного N, уже исключённого по факту потери, уточнение её доли не нужно "
                  "для решения пороговой задачи. Такие оценки остаются диагностическими с честно указанным ДИ. "
                  "Необходимость дорогого уточнения оценивается отдельно: "
                  "[precision-cost-assessment.json](results/precision-cost-assessment.json). "
                  "Порог зависит от выбранного фиксированного R₀; увеличение дополнительной серии "
                  "не изменяет согласованный порог при R₀. При сравнении распределений R₀ одинаков, "
                  "а случайные нарушения монотонности и ограниченность набора N сохраняются. "
                  "Строгий глобальный максимум N с нулевой вероятностью потерь "
                  "не установлен конечным экспериментом.", "",
                  "В исходных данных наблюдалась немонотонность Exp при α=10: "
                  "N=800 — одна потеря за 128 прогонов; N=801 — ни одной за 128. "
                  "Контрольная точка N=999: средняя доля потерь 0,053405686945, "
                  "повторы 208,9398273 за 32 прогона. При доборе приводятся обновлённые оценки. "
                  "Потери возможны как при переполнении очереди, так и после исчерпания "
                  "стандартного лимита 1000 backoff; модель учитывает обе причины.", "",
                  "Дополнительное исследование — влияние конечной выборки и немонотонности "
                  "наблюдений на оценку границы потерь; целочисленные окрестности и раздельные "
                  "счётчики причин потерь сохранены в исходных данных.", "",
                  "## Короткая презентация", "",
                  "1. Постановка: общий канал, параметры варианта, два закона поступлений.",
                  "2. Модель: независимые источники, backoff, очередь, доработка когорты и баланс.",
                  "3. Результаты: две границы, Qmax, четыре зависимости с ДИ и статусами точности.",
                  "4. Выводы: нагрузка, повторные попытки, редкие потери и ограничения конечной выборки."]
        examples = ["## Первое обнаружение потерь и их причины", "",
                    "Номер первого прогона с потерей считается внутри измерительной серии данного N. "
                    "Нулевой начальный участок серии не доказывает нулевую вероятность. "
                    "Dq — сбросы очереди, Dp — сбросы при обслуживании.", "",
                    "| α | Закон | N | R | Первый прогон с потерей | Dq | Dp | Qmax |",
                    "|---:|---|---:|---:|---:|---:|---:|---:|"]
        for d, a, n in [("exp",10,799),("exp",10,800),("exp",10,801),("exp",10,804),
                         ("exp",10,806),("uniform",10,808),("uniform",10,810),("exp",50,158)]:
            group = self.cache.get((d,a,n,"measure"), [])
            if group:
                first = next((i for i,r in enumerate(group,1) if r["lost"]), "—")
                examples.append(f"| {a} | {d} | {n} | {len(group)} | {first} | "
                                f"{sum(r['queue_drops'] for r in group)} | {sum(r['phy_drops'] for r in group)} | "
                                f"{max(r['q_max'] for r in group)} |")
        examples.append("")
        place = lines.index("## Короткая презентация")
        lines[place:place] = examples
        atomic_text(Path(__file__).with_name("REPORT.md"), "\n".join(lines) + "\n")

    def refresh_roles(self, cases, targets):
        roles = {}
        def add(d, a, n, role):
            if n is not None and 1 <= n <= self.args.max_n:
                key = (d, a, n)
                roles.setdefault(key, set()).add(role)
                targets.add(key)
        for case in cases:
            d, a = case["dist"], case["alpha"]
            loss_n = case["loss"]["n"]
            add(d, a, loss_n, "final_loss")
            if loss_n is not None:
                positives = [s["n"] for (dd, aa, _), s in self.summaries.items()
                             if (dd, aa) == (d, a) and s["fixed_loss"]["complete"] and s["fixed_loss"]["lost"]]
                lower = min(loss_n - 2, min(positives, default=loss_n))
                for n in range(max(1, lower), min(self.args.max_n, loss_n + 2) + 1):
                    add(d, a, n, "loss_detection")
                for (dd, aa, n), s in self.summaries.items():
                    if (dd, aa) == (d, a) and n > loss_n and not s["fixed_loss"]["complete"] and not s["fixed_loss"]["lost"]:
                        add(d, a, n, "loss_detection")
            retry = case["retries"]
            lo, hi = retry["confirmed_n"], retry["rejected_n"]
            add(d, a, retry["n"], "final_retries" if lo is not None and hi == lo + 1 else "candidate_retries")
            if lo is not None and hi is not None:
                for n in range(lo, hi + 1):
                    add(d, a, n, "retries_test")
        self.point_roles = roles
        for key, s in self.summaries.items():
            s["role"] = ";".join(sorted(roles.get(key, {"diagnostic"})))
            s["required_precision"] = bool(roles.get(key, set()) & {"final_loss", "final_retries"})
            s["required_precision_met"] = (s["precise"] if "final_retries" in roles.get(key, set())
                                           else s["other_means_precise"] if "final_loss" in roles.get(key, set()) else True)
            s["required_metrics"] = ("loss;retries;q_mean;util" if "final_retries" in roles.get(key,set())
                                     else "retries;q_mean;util" if "final_loss" in roles.get(key,set()) else "")

    def needs_refinement(self, key, boundary_points):
        roles = self.point_roles.get(key, set())
        if not roles:
            return False
        s = self.summaries.get(key)
        if s is None or s["runs"] < self.args.min_runs:
            return True
        # Interrupted portions are retained, but only scheduled doubling looks
        # can be used as a statistical stopping decision.
        quotient, remainder = divmod(s["runs"], self.args.min_runs)
        scheduled = remainder == 0 and quotient & (quotient - 1) == 0
        if roles & {"final_loss", "final_retries"}:
            if not scheduled or not s["required_precision_met"]:
                return True
        if "retries_test" in roles and (not scheduled or not s["retries_resolved"] or not s["ci"]["retries"]["ok"]):
            return True
        if "loss_detection" in roles and s["runs"] < self.loss_trials:
            return True
        return False

    def expand_boundaries(self, targets, boundary_points):
        for case in self.cached_cases():
            d, a = case["dist"], case["alpha"]
            for kind in ("loss", "retries"):
                n = case[kind]["n"]
                if n is None:
                    continue
                for neighbour in range(max(1, n - 3), min(self.args.max_n, n + 4) + 1):
                    boundary_points.add((d, a, neighbour))
        targets.update(boundary_points)

    def refine(self):
        if (self.out / "finalized.json").exists():
            raise ValueError("Study finalized with recorded limitations; use --report-only")
        selected = {(d, a) for d in self.args.distributions for a in self.args.alphas}
        for d, a, n, phase in self.cache:
            if phase == "measure" and (d, a) in selected:
                self.summarize(d, a, n)
        plan_path = self.out / "progress.json"
        if plan_path.exists():
            plan = json.loads(plan_path.read_text())
            targets = {tuple(k) for k in plan["targets"] if tuple(k[:2]) in selected}
            boundary_points = {tuple(k) for k in plan["boundary_points"] if tuple(k[:2]) in selected}
        else:
            targets = set(self.summaries)
            boundary_points = set()
            old = json.loads((self.out / "boundaries.json").read_text())
            for case in old:
                d, a = case["dist"], case["alpha"]
                if (d, a) not in selected:
                    continue
                loss_n = case["loss"]["n"]
                right = case["loss"]["next_n"] or loss_n + 1
                observed_all = case["loss"].get("observed_all_n", loss_n)
                positives = [s["n"] for s in self.summaries.values()
                             if (s["dist"], s["alpha"]) == (d, a) and s["lost"]]
                left = min(loss_n, min(positives, default=loss_n))
                loss_range = range(max(1, left - 3), min(self.args.max_n, max(right, observed_all) + 3) + 1)
                retry_n = case["retries"]["n"]
                retry_range = range(max(1, retry_n - 3), min(self.args.max_n, retry_n + 4) + 1)
                for n in set(loss_range) | set(retry_range):
                    boundary_points.add((d, a, n))
            targets |= boundary_points
        self.checkpoint(targets, boundary_points, plots=True)
        while True:
            if (self.out / "stop-requested").exists():
                self.checkpoint(targets, boundary_points, stopped=True, plots=True)
                return 2
            self.expand_boundaries(targets, boundary_points)
            self.refresh_roles(self.cached_cases(), targets)
            pending = [k for k in targets if self.needs_refinement(k, boundary_points)]
            if not pending:
                cases = self.checkpoint(targets, boundary_points, completed=True, plots=True)
                return 0 if all(c["retries"]["status"] == "adjacent_checked" for c in cases) else 2
            # Finish the least sampled points first. A rare-loss point cannot
            # prevent other cases and boundary neighbours from being examined.
            retry_estimates = {(c["dist"], c["alpha"]): c["retries"]["n"] for c in self.cached_cases()}
            pending.sort(key=lambda k: (self.summaries.get(k, {}).get("runs", 0),
                                        abs(k[2] - (retry_estimates[(k[0], k[1])] or 1)) > 4,
                                        k[1] * k[2]**2, k[0], k[2]))
            pending = pending[:1]
            for key in pending:
                d, a, n = key
                existing = len(self.cache.get((*key, "measure"), []))
                count = self.args.min_runs
                while count <= existing:
                    count *= 2
                if self.args.max_runs:
                    count = min(count, self.args.max_runs)
                    if count <= existing:
                        self.checkpoint(targets, boundary_points, plots=True)
                        print("NOT COMPLETE: explicit --max-runs reached", flush=True)
                        return 2
                print(f"REFINE {d} alpha={a} N={n}: {existing} -> {count}", flush=True)
                atomic_text(self.out / "active.json", json.dumps(dict(dist=d, alpha=a, n=n,
                            from_runs=existing, target_runs=count, pid=os.getpid()), indent=2) + "\n")
                self.sample(d, a, n, "measure", count)
                if not self.cache[(*key, "measure")]:
                    self.checkpoint(targets, boundary_points, stopped=True, plots=True)
                    return 2
                s = self.summarize(d, a, n)
                print(f"  loss={s['ci']['loss']['mean']:.8g}, retries={s['ci']['retries']['mean']:.8g}, "
                      f"precision={'OK' if s['precise'] else 'NOT MET'}", flush=True)
                self.checkpoint(targets, boundary_points, active=dict(dist=d, alpha=a, n=n))
                if (self.out / "stop-requested").exists():
                    self.checkpoint(targets, boundary_points, stopped=True, plots=True)
                    return 2
            if time.monotonic() - self.last_plotted >= 60:
                self.checkpoint(targets, boundary_points, plots=True)

    def write_results(self, cases, plots=True):
        summaries = sorted(self.summaries.values(), key=lambda s: (s["alpha"], s["dist"], s["n"]))
        fields = ["dist", "alpha", "n", "runs", "lost", "generated", "loss_runs",
                  "q_max_observed", "precise", "retries_resolved", "interval_tail", "loss_zero_upper",
                  "role", "required_precision", "required_precision_met", "required_metrics", "other_means_precise", "planned_look",
                  "fixed_loss_runs", "fixed_loss_complete", "fixed_loss_lost", "fixed_loss_mean", "fixed_loss_run_upper_99",
                  "pilot_runs", "measure_runs", "adjusted_interval_tail", "precise_adjusted", "other_means_precise_adjusted"]
        fields += [f"{m}_{k}" for m in METRICS for k in ("mean", "low", "high", "half", "relative")]
        fields += [f"{m}_{k}" for m in METRICS for k in ("variance", "std", "se", "adjusted_low", "adjusted_high", "adjusted_half", "adjusted_relative")]
        csv_path = self.out / "summary.csv"
        temporary = csv_path.with_suffix(".csv.tmp")
        with temporary.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            for s in summaries:
                row = {k: s[k] for k in fields if k in s}
                row.update({f"{m}_{k}": s["ci"][m][k] for m in METRICS
                            for k in ("mean", "low", "high", "half", "relative")})
                fixed = s["fixed_loss"]
                row.update(fixed_loss_runs=fixed["runs"], fixed_loss_complete=fixed["complete"],
                           fixed_loss_lost=fixed["lost"], fixed_loss_mean=fixed["ci"]["mean"],
                           fixed_loss_run_upper_99=fixed["run_probability_upper_99"])
                if "moments" in s:
                    row.update({f"{m}_{k}": s["moments"][m][k] for m in METRICS for k in ("variance", "std", "se")})
                    row.update({f"{m}_adjusted_{k}": s["decision_ci"][m][k] for m in METRICS
                                for k in ("low", "high", "half", "relative")})
                writer.writerow(row)
            f.flush()
            os.fsync(f.fileno())
        temporary.replace(csv_path)
        atomic_text(self.out / "boundaries.json", json.dumps(cases, ensure_ascii=False, indent=2) + "\n")
        self.write_fixed_loss_table(summaries)

        def value(s, m):
            c = s["ci"][m]
            return "0 (не наблюдалось)" if c["mean"] == 0 else f"{c['mean']:.5g} ± {c['half']:.2g}"

        finalized = any("moments" in s for s in summaries)
        lines = ["# Реальные результаты csma-v3", "", f"Версия ns-3: {self.version}.", "",
                 ("Исследование завершено с зафиксированными статистическими ограничениями. "
                  "Все корректные поисковые и измерительные прогоны объединены по (α, закон, N); "
                  "только первый критерий использует отдельный фиксированный измерительный префикс. "
                  "Основные интервалы — обычные 99%-е t/ЦПТ-интервалы; усиленные интервалы сохранены в CSV "
                  "и используются для подтверждения порога повторов." if finalized else "Промежуточные результаты."), "",
                 ("Основные интервалы — номинальные 99%-е t/ЦПТ-интервалы. "
                  "Для подтверждения порога повторов сохранены усиленные интервалы; "
                  "адаптивный поиск и объединение фаз не дают строгой совместной гарантии для порогов. "
                  if finalized else "Интервалы Стьюдента с поправкой на число просмотров и пять средних; "
                  "приближённое совместное покрытие не ниже 99% для фиксированного N. ")+
                 "Точность проверяется по исходной полуширине, до ограничения нижней границы нулём. "
                 "Критерий ±5% относится к потерям, повторам, средней очереди и занятости; "
                 "Qmax — наблюдаемый максимум, точность среднего Qmax не требуется.", "",
                 f"Первый порог использует только первые {self.loss_trials} измерительных прогонов при каждом N. "
                 "Дополнительные прогоны не меняют этот порог. Полная таблица ниже использует все накопленные измерения; "
                 "положительные потери в ней могут находиться за пределами фиксированного префикса.", "",
                 "| α | Закон | Наибольшее N без потерь (фиксированный префикс) | Прогоны | N справа | Потери справа в префиксе | Статус |",
                 "|---:|---|---:|---:|---:|---:|---|"]
        for case in cases:
            d, a, b = case["dist"], case["alpha"], case["loss"]
            s = self.summaries.get((d, a, b["n"]))
            nxt = self.summaries.get((d, a, b["next_n"]))
            lines.append(f"| {a} | {d} | {b['n']} | {s['fixed_loss']['runs'] if s else '—'} | "
                         f"{b['next_n']} | {nxt['fixed_loss']['lost'] if nxt else '—'} | {b['status']} |")
        lines += ["", "| α | Закон | N при retries ≤ 2 | retries: среднее ± h | Qmax наблюд. | Статус |",
                  "|---:|---|---:|---|---:|---|"]
        for case in cases:
            d, a, b = case["dist"], case["alpha"], case["retries"]
            s = self.summaries.get((d, a, b["n"]))
            lines.append(f"| {a} | {d} | {b['n']} | {value(s, 'retries') if s else '—'} | "
                         f"{s['q_max_observed'] if s else '—'} | {b['status']} |")
        lines += ["", "Только adjacent_checked означает проверенную соседнюю границу при принятой "
                  "монотонности. uncertain — порог или соседняя граница не подтверждены; "
                  "для повторов ДИ может пересекать 2. precision_not_met — точность "
                  "5% не достигнута; max_n_reached — верхняя граница поиска не найдена; "
                  "nonmonotone_observed — случайная немонотонность наблюдений не позволяет "
                  "объявить глобальный максимум; это не означает ошибку модели. "
                  "Для потерь N — максимум только среди исследованных измерительных точек.", "",
                  "Отсутствие потерь во всех прогонах означает только отсутствие наблюдаемых потерь. "
                  "Не является доказательством нулевой вероятности. Число повторений влияет на такую границу. "
                  "Для нулевых выборок численный ДИ среднего не оценивается.", "",
                  "| α | Закон | N | R | Потери ± h | Повторы ± h | Qср ± h | Среднее Qmax ± h | Qmax наблюд. | Занятость ± h | ±5% |",
                  "|---:|---|---:|---:|---|---|---|---|---:|---|---|"]
        for s in summaries:
            lines.append(f"| {s['alpha']} | {s['dist']} | {s['n']} | {s['runs']} | "
                         + " | ".join(value(s, m) for m in METRICS[:-1])
                         + f" | {s['q_max_observed']} | {value(s, 'util')} | {'да' if s['precise'] else 'НЕТ'} |")
        atomic_text(self.out / "results.md", "\n".join(lines) + "\n")
        if plots:
            self.plot(summaries)

    def write_fixed_loss_table(self, summaries):
        fields = ["dist", "alpha", "n", "runs", "lost", "generated", "loss_runs", "loss_mean",
                  "loss_low", "loss_high", "loss_half", "loss_relative", "run_probability_upper_99"]
        path = self.out / "loss-fixed.csv"
        temporary = path.with_suffix(".csv.tmp")
        with temporary.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            for s in summaries:
                fixed = s["fixed_loss"]
                if not fixed["complete"]:
                    continue
                row = dict(dist=s["dist"], alpha=s["alpha"], n=s["n"], runs=fixed["runs"],
                           lost=fixed["lost"], generated=fixed["generated"], loss_runs=fixed["loss_runs"],
                           run_probability_upper_99=fixed["run_probability_upper_99"])
                row.update({f"loss_{k}": fixed["ci"][k] for k in ("mean", "low", "high", "half", "relative")})
                writer.writerow(row)
            f.flush()
            os.fsync(f.fileno())
        temporary.replace(path)

    def plot(self, summaries):
        os.environ.setdefault("MPLCONFIGDIR", str(self.out / ".matplotlib"))
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        for alpha in self.args.alphas:
            fig, axes = plt.subplots(2, 2, figsize=(11, 7))
            for dist, color in (("exp", "tab:blue"), ("uniform", "tab:orange")):
                points = [s for s in summaries if s["alpha"] == alpha and s["dist"] == dist]
                for ax, metric, label in zip(axes.flat, ("loss", "retries", "q_mean", "util"),
                                             ("Доля потерь", "Повторов / принятый пакет", "Очередь, пакеты", "Доля занятости")):
                    if not points:
                        continue
                    ax.errorbar([s["n"] for s in points], [s["ci"][metric]["mean"] for s in points],
                                yerr=[[min(s["ci"][metric]["mean"], s["ci"][metric]["half"] or 0)
                                       for s in points],
                                      [s["ci"][metric]["half"] or 0 for s in points]],
                                fmt="o-", ms=3, capsize=2, label=dist, color=color)
                    if metric == "q_mean":
                        ax.plot([s["n"] for s in points], [s["q_max_observed"] for s in points],
                                ":", color=color, label=f"{dist}: Qmax наблюд.")
                    ax.set(xlabel="N", ylabel=label)
                    ax.grid(alpha=0.25)
                    ax.legend(fontsize=8)
            axes[0, 1].axhline(2, color="black", linestyle="--", linewidth=0.8)
            fig.suptitle(f"CSMA 100 Мбит/с, 30 м, α={alpha}; все прогоны, номинальные 99%-е ДИ")
            fig.tight_layout()
            fig.savefig(self.out / f"alpha-{alpha}.png", dpi=150)
            plt.close(fig)
            self.plot_boundary_details(alpha, summaries, plt)

    def plot_boundary_details(self, alpha, summaries, plt):
        from matplotlib.ticker import MaxNLocator
        cases = [c for c in self.cached_cases() if c["alpha"] == alpha]
        if not cases:
            return
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        for dist, color in (("exp", "tab:blue"), ("uniform", "tab:orange")):
            case = next((c for c in cases if c["dist"] == dist), None)
            if case is None:
                continue
            for ax, kind, metric, radius in zip(axes, ("loss", "retries"), ("loss", "retries"), (8, 2)):
                centre = case[kind]["n"]
                if centre is None:
                    continue
                points = [s for s in summaries if s["alpha"] == alpha and s["dist"] == dist
                          and abs(s["n"] - centre) <= radius]
                if kind == "loss":
                    points = [s for s in points if s["fixed_loss"]["complete"]]
                else:
                    points = [s for s in points if s["runs"] >= 32]
                if not points:
                    continue
                intervals = [s["fixed_loss"]["ci"] if kind == "loss" else s.get("decision_ci",s["ci"])[metric] for s in points]
                ax.errorbar([s["n"] for s in points], [c["mean"] for c in intervals],
                            yerr=[[min(c["mean"], c["half"] or 0) for c in intervals],
                                  [c["half"] or 0 for c in intervals]],
                            fmt="o-", ms=4, capsize=3, color=color, label=dist)
                ax.axvline(centre, color=color, linestyle=":", alpha=0.6)
        axes[0].set(yscale="symlog", xlabel="N", ylabel="Доля потерь", title=f"Потери: первые R₀={self.loss_trials} прогонов")
        axes[0].set_yscale("symlog", linthresh=1e-8)
        axes[0].set_ylim(bottom=0)
        axes[1].set(xlabel="N", ylabel="Повторов / принятый пакет", title="Окрестность порога повторов")
        axes[1].axhline(2, color="black", linestyle="--", linewidth=1)
        for ax in axes:
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.grid(alpha=0.25)
            if ax.lines:
                ax.legend()
        fig.suptitle(f"CSMA, α={alpha}; приближённые ДИ, R указан в таблицах")
        fig.tight_layout()
        fig.savefig(self.out / f"boundaries-alpha-{alpha}.png", dpi=160)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--ns3", type=Path, help="Built ns-3 source tree; locate binary in build/scratch")
    source.add_argument("--binary", type=Path, help="Built csma-v3 executable")
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--alphas", type=int, nargs="+", choices=[10, 50, 100], default=[10, 50, 100])
    parser.add_argument("--distributions", nargs="+", choices=["exp", "uniform"], default=["exp", "uniform"])
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--search-runs", type=int, default=8)
    parser.add_argument("--min-runs", type=int, default=32)
    parser.add_argument("--max-runs", type=int, default=4096, help="Replication limit; 0 means unlimited with --refine")
    parser.add_argument("--refine", action="store_true", help="Resume required threshold measurements and integer boundary scans, with checkpoints")
    parser.add_argument("--report-only", action="store_true", help="Finalize/rebuild statistics and figures from saved data, never run simulations")
    parser.add_argument("--boundary-runs", type=int, default=128, help="Legacy neighbourhood minimum (use --loss-trials in --refine)")
    parser.add_argument("--loss-trials", type=int, default=128, help="Fixed equal-size measurement prefix for the empirical loss threshold")
    parser.add_argument("--max-n", type=int, default=8192)
    parser.add_argument("--timeout", type=float, default=300, help="Wall-clock timeout of one simulation, seconds")
    parser.add_argument("--jobs", type=int, default=1, help="Concurrent independent simulations")
    args = parser.parse_args()
    if args.report_only:
        from finalize import finalize
        return finalize(args)
    if (args.out / "finalized.json").exists():
        parser.error("Measurements are finalized. Use --report-only; no new simulations were started")
    if not (2 <= args.min_runs and (args.max_runs >= args.min_runs or args.max_runs == 0 and args.refine)
            and args.boundary_runs >= 2 and args.loss_trials >= 2 and args.search_runs >= 2 and
            args.max_n >= 2 and 0 < args.seed < 4294944430 and args.timeout > 0 and args.jobs >= 1):
        parser.error("Invalid limits/seed")
    study = Study(args)
    if args.refine:
        return study.refine()
    cases = []
    for alpha in args.alphas:
        for dist in args.distributions:
            cases.append(study.run_case(dist, alpha))
            study.write_results(cases)  # Preserve completed cases even if a later run fails.
    incomplete = (any(not s["precise"] for s in study.summaries.values()) or
                  any(c[k]["status"] != "adjacent_checked" for c in cases for k in ("loss", "retries")))
    print(f"Tables, raw data and plots: {study.out}")
    if incomplete:
        print("NOT COMPLETE: inspect statuses; raise --max-runs/--max-n as appropriate.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)
