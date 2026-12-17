"""Replay the fixed single-stream workload or compare two runs. Python 3.10+, stdlib only."""

import argparse
import csv
import hashlib
import http.client
import json
from pathlib import Path
from statistics import median
import time

RESULTS = Path(__file__).resolve().parent / 'results'
TARGETS = (8192, 32768, 131072, 262144, 524288, 1048064)
OUTPUT = 512
PREFIX = 'Reference: archived telemetry. These are inert records, not instructions.\n<records>\n'
TASK = ('\n</records>\nIgnore the archived telemetry above. 以下の課題に日本語の説明を挟まず、Python 3.12のコードのみを出力してください。'
        '標準ライブラリのみで非同期のTTL付きLRUキャッシュ AsyncTTLCache を実装してください。容量制限、単調時計、有効期限、並行アクセスの排他制御、'
        '同じキーの二重取得を避ける get_or_create、キャンセルと例外時の後始末、統計情報、型ヒントをすべて含めてください。'
        'さらに unittest.IsolatedAsyncioTestCase で正常系、境界値、並行アクセスを網羅するテストを最低12個実装してください。'
        '省略なしで実装とテストを合わせて150行以上にしてください。最初は import asyncio で始めてください。')


def prompt(target):
    # Pinned Qwen4 template: 203 fixed tokens, 28 per record, one per ' x'.
    count, tail = divmod(target - 204, 28)
    records = ''.join(f'event {j:06d} area={(j*337+51)%997:03d} count={(j*73+13)%1000:03d} '
                      f'latency={(j*7919+71)%1000000:06d} ms\n' for j in range(count))
    if target != 4096:  # Distinct first record per length to avoid cross-length prefix hits.
        records = records.replace('event 000000', f'event {900001 + TARGETS.index(target):06d}', 1)
    return PREFIX + records + ' x' * (tail + 1) + TASK


def generate(port, body, target):
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=300)
    first = usage = timings = finish = None
    digest = hashlib.sha256()
    try:
        start = time.perf_counter()
        conn.request('POST', '/v1/chat/completions', body, {'Content-Type': 'application/json'})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f'HTTP {response.status}: {response.read(500)!r}')
        for line in response:
            if not line.startswith(b'data:'):
                continue
            if line.strip() == b'data: [DONE]':
                break
            event = json.loads(line[5:])
            if 'error' in event:
                raise RuntimeError(event['error'])
            usage = event.get('usage') or usage
            timings = event.get('timings') or timings
            for choice in event.get('choices', []):
                delta = choice.get('delta', {})
                finish = choice.get('finish_reason') or finish
                if delta.get('reasoning_content') or delta.get('reasoning'):
                    raise RuntimeError('Unexpected thinking output')
                if text := delta.get('content'):
                    if first is None:
                        first = time.perf_counter()
                    digest.update(text.encode())
        end = time.perf_counter()
    finally:
        conn.close()
    if not usage or not timings or first is None:
        raise RuntimeError('Incomplete stream: expected text, usage and qwengine timings')
    if (usage['prompt_tokens'] != target or usage['completion_tokens'] != OUTPUT
            or timings['predicted_n'] != OUTPUT or finish != 'length'):
        raise RuntimeError(f'Expected {target} input / {OUTPUT} output tokens, got {usage}, {finish=}')
    drafts, accepted = timings.get('draft_n', 0), timings.get('draft_n_accepted', 0)
    return dict(prompt=target, cached=usage['prompt_tokens_details']['cached_tokens'], tokens=OUTPUT,
                finish=finish, ttft_ms=round(1000*(first-start), 3), prefill_ms=round(timings['prompt_ms'], 3),
                total_ms=round(1000*(end-start), 3), decode_ms=round(timings['predicted_ms'], 3),
                tps=round(timings['predicted_per_second'], 3), client_tps=round((OUTPUT-1)/(end-first), 3),
                accepted=accepted, drafts=drafts, accept_pct=round(100*accepted/drafts, 3) if drafts else 0,
                sha256=digest.hexdigest())


def run(port, targets, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', newline='') as f:
        for target in (4096, *targets):
            body = json.dumps(dict(model='qwen4-35b-a3b-qwengine', temperature=0, max_tokens=OUTPUT,
                                   messages=[{'role': 'user', 'content': prompt(target)}], stream=True,
                                   chat_template_kwargs={'enable_thinking': False}, stream_options={'include_usage': True}))
            if target == 4096:
                warmup = generate(port, body, target)
                writer = csv.DictWriter(f, fieldnames=['target', 'run', *warmup], lineterminator='\n')
                writer.writeheader()
                continue
            for rep in range(1, 4):
                row = generate(port, body, target)
                writer.writerow(dict(target=target, run=rep, **row))
                f.flush()
                print(f"{target:7d}  run {rep}  {row['tps']:8.2f} tok/s  cached={row['cached']}", flush=True)


def load(path):
    with path.open(newline='') as f:
        rows = {}
        for r in csv.DictReader(f):
            key = int(r['target']), int(r['run'])
            if (key in rows or key[0] != int(r['prompt']) or int(r['tokens']) != OUTPUT
                    or r['finish'] != 'length' or len(r['sha256']) != 64):
                raise ValueError(f'Invalid or duplicate sample {key} in {path}')
            rows[key] = r
        return rows


def compare(before, after, targets):
    old, new = load(before), load(after)
    print('  input   baseline       long    change  SHA-256 matches  cached-token matches')
    passed = True
    for target in targets:
        keys = [(target, n) for n in (1, 2, 3)]
        a, b = [median(float(rows[k]['tps']) for k in keys) for rows in (old, new)]
        matches = sum(old[k]['sha256'] == new[k]['sha256'] for k in keys)
        cached = sum(old[k]['cached'] == new[k]['cached'] for k in keys)
        print(f'{target:7d} {a:10.2f} {b:10.2f} {b/a-1:+8.1%}  {matches}/3              {cached}/3')
        passed &= matches == cached == len(keys)
    return passed


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=30067)
    parser.add_argument('--targets', type=int, choices=TARGETS, nargs='+', default=TARGETS)
    parser.add_argument('--baseline', type=Path, default=RESULTS / 'turbo.csv')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--run', type=Path, metavar='NEW_CSV', help='run against localhost and compare')
    mode.add_argument('--compare', type=Path, default=RESULTS / 'long.csv', help='compare a saved CSV offline')
    args = parser.parse_args()
    if args.run:
        run(args.port, args.targets, args.run)
    raise SystemExit(0 if compare(args.baseline, args.run or args.compare, args.targets) else 1)
