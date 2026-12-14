# 用固定测试集评估手册检索的命中率、型号内容匹配率和耗时。
import json
from time import perf_counter

from ingest import EMBEDDING, ROOT, search, split_chapters


def evaluate():
    """逐题查询前三条结果，按完整章节标题判断命中。"""
    print(f'向量模型：{EMBEDDING}')
    cases = json.loads((ROOT / 'tests/eval_cases.json').read_text(encoding='utf-8'))
    if not cases:
        raise SystemExit('评估集为空。')
    manuals = {
        path.stem: set(split_chapters(path.read_text(encoding='utf-8-sig')))
        for path in (ROOT / 'data').glob('*.txt')
    }
    hit1 = hit3 = matched = returned = 0
    elapsed = 0.0
    for case in cases:
        model, expected = case['model'], case['expected_chapter']
        start = perf_counter()
        results = search(case['query'], model, k=3)
        elapsed += perf_counter() - start

        # search 不返回型号，用对应手册的章节和正文核对片段归属。
        chapters = [r['chapter'] for r in results]
        returned += len(results)
        matched += sum((r['chapter'], r['text']) in manuals[model] for r in results)
        hit1 += expected in chapters[:1]
        hit3 += expected in chapters
        if expected not in chapters:
            print(f"[{case['id']}] {model} | {case['query']}")
            print(f"预期：{expected}\n实际：{' | '.join(chapters) or '无结果'}\n")

    if not returned:
        raise SystemExit('所有查询均无结果，请检查型号并先运行 python scripts/ingest.py ingest。')
    total = len(cases)
    print(f'Hit@1：{hit1}/{total} ({hit1 / total:.2%})')
    print(f'Hit@3：{hit3}/{total} ({hit3 / total:.2%})')
    print(f'型号手册内容匹配：{matched}/{returned} ({matched / returned:.2%})')
    print(f'平均检索耗时（含首次查询）：{elapsed * 1000 / total:.2f} ms')


if __name__ == '__main__':
    evaluate()
