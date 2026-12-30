"""Live regression test for a dedicated qwengine-serve with its default six slots."""

import argparse
import hashlib
import http.client
import json


def generate(port, prompt):
    body = json.dumps(dict(model='qwen4-35b-a3b-qwengine', messages=[dict(role='user', content=prompt)],
                           temperature=0, max_tokens=64, reasoning_effort='off', return_progress=True,
                           stream=True, stream_options={'include_usage': True}))
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=180)
    positions = []
    text = []
    usage = None
    try:
        conn.request('POST', '/v1/chat/completions', body, {'Content-Type': 'application/json'})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(response.read(500))
        for line in response:
            if not line.startswith(b'data:'):
                continue
            if line.strip() == b'data: [DONE]':
                break
            event = json.loads(line[5:])
            if 'error' in event:
                raise RuntimeError(event['error'])
            usage = event.get('usage') or usage
            if 'prompt_progress' in event:
                pos = event['prompt_progress']['processed']
                if not positions or positions[-1] != pos:
                    positions.append(pos)
            for choice in event.get('choices', []):
                text.append(choice.get('delta', {}).get('content') or '')
    finally:
        conn.close()
    if not usage or not any(text):
        raise RuntimeError('Incomplete response')
    return usage['prompt_tokens'], usage['prompt_tokens_details']['cached_tokens'], positions, ''.join(text)


def check(port, chunk):
    stride = ((4096 + chunk - 1) // chunk) * chunk
    records = ''.join(f'{i:06d} item {(i * 71) % 997:03d}\n' for i in range(stride))
    prompt = records + 'Write Python code to sort these records by item, then by ID.'
    n, cache, positions, text = generate(port, prompt)
    expected = list(range(0, n, chunk)) + [n]
    if cache or positions != expected or n <= 6 * stride:
        raise AssertionError((cache, positions, expected))
    # The exact prompt end is not reusable: prefill must still produce the final logits.
    checkpoint = (n - 1) // stride * stride
    for _ in range(2):
        total, cache, positions, replay = generate(port, prompt)
        if total != n or cache != checkpoint or positions != list(range(cache, n, chunk)) + [n]:
            raise AssertionError((total, cache, positions, checkpoint))
        if replay != text:
            raise AssertionError('Greedy replay diverged from cold output')
    print(f'chunk={chunk} prompt={n} cached={cache} sha256={hashlib.sha256(text.encode()).hexdigest()}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=30067)
    parser.add_argument('--chunk', type=int, required=True)
    args = parser.parse_args()
    check(args.port, args.chunk)
