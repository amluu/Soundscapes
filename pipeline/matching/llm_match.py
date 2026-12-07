"""Pick each segment's clip with an LLM, from a shortlist of candidate captions (e.g. MiniLM's top 10).

    python pipeline/matching/llm_match.py --candidates data/processed/hobbit.minilm.top10.csv
"""
import argparse
import csv
import json
import os
import re
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from pipeline.classifier.llm_classify import api_key, chat, flat

PROMPT = """You are helping build a soundscape for a novel. Below is a sentence from the book and a \
numbered list of sound clips, each described by a caption. Pick the clip that best matches what a listener \
would hear during the target sentence. Judge by the scene, not by shared words. If none of the clips fits, \
answer 0. Answer with the clip number only.

Previous sentence: {prev}
Target sentence: {text}

Clips:
{clips}"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--candidates', required=True, help='segment_id, rank, audiocaps_id, youtube_id, start_sec, caption')
    ap.add_argument('--model', default='qwen3.8')
    ap.add_argument('--base-url', default='https://ol.sci.pitt.edu')
    ap.add_argument('--max-tokens', type=int, default=4000)
    ap.add_argument('--no-think', action='store_true')
    ap.add_argument('--id', default='hobbit')
    ap.add_argument('--out', default='data/processed')
    ap.add_argument('--json-out', default='output')
    a = ap.parse_args()
    a.key = api_key()

    with open(os.path.join(a.out, f'{a.id}.segments.json'), encoding='utf-8') as f:
        book = json.load(f)
    segs = book['segments']
    cands = defaultdict(list)
    with open(a.candidates, newline='', encoding='utf-8') as f:
        for r in sorted(csv.DictReader(f), key=lambda r: int(r['rank'])):
            cands[int(r['segment_id'])].append(r)
    print(f'{len(cands)} segments to match')

    rows = []
    for n, s in enumerate(segs):
        s['has_sound'], s['clip'] = False, None
        if s['id'] not in cands:
            continue
        if len(rows) % 25 == 24:
            print(f'  {len(rows) + 1}/{len(cands)}')
        c = cands[s['id']]
        prev = flat(segs[n - 1]['text']) if n and segs[n - 1].get('chapter') == s.get('chapter') else '(start of chapter)'
        clips = '\n'.join(f"{r}. {x['caption']}" for r, x in enumerate(c, 1))
        reply = chat(PROMPT.format(prev=prev, text=flat(s['text']), clips=clips), a)
        nums = [int(x) for x in re.findall(r'\d+', reply)]
        pick = nums[0] if nums and 1 <= nums[0] <= len(c) else 0
        if pick:
            x = c[pick - 1]
            s['has_sound'] = True
            s['clip'] = {'audiocaps_id': x['audiocaps_id'], 'start_sec': float(x['start_sec']),
                         'ytid': x['youtube_id'], 'caption': x['caption']}
        rows.append([s['id'], pick, c[0]['youtube_id'], s['clip']['ytid'] if pick else '', reply])

    with open(os.path.join(a.out, f'{a.id}.llm_match.{a.model}.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['segment_id', 'pick', 'top1_ytid', 'llm_ytid', 'reply'])
        w.writerows(rows)
    os.makedirs(a.json_out, exist_ok=True)
    with open(os.path.join(a.json_out, f'{a.id}.llm.gated.soundscape.json'), 'w', encoding='utf-8') as f:
        json.dump(book, f, indent=1, ensure_ascii=False)
    picks = [r[1] for r in rows]
    print(f'of {len(picks)}: top-1 {picks.count(1)}, another candidate {sum(p > 1 for p in picks)}, none {picks.count(0)}')


if __name__ == '__main__':
    main()
