"""로컬 오픈소스 모델로 텍스트 생성. API 비용 전혀 없음, GPU 로컬 추론.

Claude Pro 한도와 완전히 무관하게 동작한다. 여러 모델을 바꿔가며 쓸 수 있게
model_name을 인자로 받는다 (한 번에 하나씩 로드/언로드).
"""
import difflib
import gc
import re
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL = "Qwen/Qwen3-8B"
# GPU 0은 이미 다른 작업에서 사용 중이라 회피. 큰 모델(32B 등)은 1,2번 GPU에 자동 분산.
MAX_MEMORY = {0: "0GiB", 1: "45GiB", 2: "45GiB", "cpu": "0GiB"}

FOR_TUNING = Path(__file__).resolve().parent.parent / "for_tuning"

# 모델별로 "카테고리 그룹 이름 -> adapter 경로"를 등록한다.
# 채권 하나를 고치겠다고 섹터·투자전략까지 같이 흔들리는 걸 막기 위해, 카테고리를
# 두 그룹으로 나눠 어댑터도 따로 학습·적용한다 (교차 평가에서 실제로 bond가
# 묻히는 걸 확인한 뒤 분리하기로 함).
#
# macro_bond 어댑터는 4차 평가(paperwork/2026-10-31_finetuning_rubric_eval.md)에서
# base보다 크게 나빴는데(25점 만점 15.33 -> 8.75, 학습 40건 과적합으로 반복 생성 심화)
# 2026-11-01 커밋에 섞여 배포됐다. 그 뒤 매크로·채권 리포트가 반토막 나고 섹션째
# 반복되는 증상이 나와서(2026-12-05 확인) 등록에서 빼고 매크로·채권은 base로 돌린다.
ADAPTER_PATHS = {
    "Qwen/Qwen3-14B": {
        "sector_strategy": str(FOR_TUNING / "qwen3_14b_lora_sector_strategy"),
    },
}
# 여기 없는 카테고리는 어댑터를 끄고 base 모델로 생성해야 한다 (summarize.generate).
# 어댑터 이름만 안 넘기면 PEFT가 마지막으로 켜진 어댑터를 그대로 쓰기 때문.
CATEGORY_TO_GROUP = {
    "sector": "sector_strategy", "strategy": "sector_strategy",
}

_loaded = {}  # model_name -> (model, tokenizer, loaded_adapter_names: list[str])


def load_model(model_name: str = DEFAULT_MODEL):
    if model_name not in _loaded:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=torch.bfloat16, device_map="auto", max_memory=MAX_MEMORY
        )
        loaded_names = []
        for name, path in ADAPTER_PATHS.get(model_name, {}).items():
            if not Path(path).exists():
                continue
            if not loaded_names:
                model = PeftModel.from_pretrained(model, path, adapter_name=name)
            else:
                model.load_adapter(path, adapter_name=name)
            loaded_names.append(name)
        if loaded_names:
            model.eval()
        _loaded[model_name] = (model, tokenizer, loaded_names)
    return _loaded[model_name]


def unload_model(model_name: str):
    if model_name in _loaded:
        del _loaded[model_name]
        gc.collect()
        torch.cuda.empty_cache()


def ask_local(
    prompt: str,
    model_name: str = DEFAULT_MODEL,
    max_new_tokens: int = 4096,
    use_adapter: bool = True,
    repetition_penalty: float = 1.0,
    no_repeat_ngram_size: int = 0,
    adapter_group: str | None = None,
    temperature: float = 0.6,
    top_p: float = 0.9,
) -> str:
    """use_adapter=False로 주면, LoRA가 등록된 모델이어도 base 모델로만 생성한다.
    (adapter가 학습받지 않은 형태의 과제 - 예: 아주 짧은 요약 - 에 쓰기 위함)

    adapter_group: "macro_bond" 또는 "sector_strategy" 중 하나를 주면 해당 어댑터로
    전환해서 생성한다 (둘 다 베이스 모델에 로드돼 있고, 전환만 한다 - 재로딩 없음)."""
    model, tokenizer, loaded_names = load_model(model_name)
    if adapter_group and adapter_group in loaded_names:
        model.set_adapter(adapter_group)
    messages = [{"role": "user", "content": prompt}]
    kwargs = {"tokenize": False, "add_generation_prompt": True}
    try:
        text = tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
    except TypeError:
        # enable_thinking을 지원하지 않는 모델(Llama 등)
        text = tokenizer.apply_chat_template(messages, **kwargs)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    gen_kwargs = dict(
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        do_sample=True,
        repetition_penalty=repetition_penalty,
        pad_token_id=tokenizer.eos_token_id,
    )
    if no_repeat_ngram_size:
        gen_kwargs["no_repeat_ngram_size"] = no_repeat_ngram_size

    is_peft = hasattr(model, "disable_adapter")
    with torch.no_grad():
        if is_peft and not use_adapter:
            with model.disable_adapter():
                output = model.generate(**inputs, **gen_kwargs)
        else:
            output = model.generate(**inputs, **gen_kwargs)

    generated = output[0][inputs["input_ids"].shape[1]:]
    result = tokenizer.decode(generated, skip_special_tokens=True)
    result = re.sub(r"<think>.*?</think>", "", result, flags=re.DOTALL).strip()
    result = trim_runaway_repetition(result)
    return result


def _sentence_loop_cutoff(text: str, window: int = 10, threshold: float = 0.55, min_matches: int = 3):
    """문장 단위 근접중복 반복(완전 동일 문장 뿐 아니라 "트럼프 대통령은" <->
    "트럼프 대통령이"처럼 살짝 다른 표현으로 번갈아 반복되는 경우도 포함)을 찾아
    그 루프가 시작된 지점의 글자 offset을 반환한다. 못 찾으면 None."""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    if len(sentences) < min_matches + 1:
        return None

    starts = []
    pos = 0
    for s in sentences:
        idx = text.find(s, pos)
        starts.append(idx)
        pos = idx + len(s)

    for i in range(len(sentences)):
        matches = [
            j for j in range(max(0, i - window), i)
            if difflib.SequenceMatcher(None, sentences[i], sentences[j]).ratio() > threshold
        ]
        if len(matches) >= min_matches:
            return starts[min(matches)], f"문장 {min(matches)}~{i}"
    return None


def _heading_loop_cutoff(text: str, threshold: float = 0.85, min_prior: int = 2, body_chars: int = 250):
    """## 헤딩 단위 반복(같은 소제목 아래 본문이 통째로 재생성되는 경우)을 찾는다.
    "관련 리포트"·"원자재 코멘트"처럼 같은 소제목이 서로 다른 내용에 재사용되는
    정상적인 경우도 많아서, 헤딩 텍스트만으론 오탐이 많다 (2026-11-01 확인).
    헤딩 + 그 아래 본문 앞부분을 합쳐서 비교해야 "같은 제목, 다른 내용"과
    "같은 제목, 같은 내용(진짜 반복)"을 구분할 수 있다.

    세 번째 등장부터 자르므로 같은 섹션 두 벌은 남는다 — 그건 remove_duplicate_content가
    뺀다 (여기서 두 번째 등장부터 자르게 바꿔봤더니, 중복 뒤에 이어지는 새 섹션까지
    통째로 날아가서 되돌림, 2026-12-05)."""
    headers = list(re.finditer(r"^#{1,6}\s+(.+)$", text, re.MULTILINE))
    if len(headers) < min_prior + 1:
        return None

    blocks = []
    for i, m in enumerate(headers):
        end = headers[i + 1].start() if i + 1 < len(headers) else min(m.end() + body_chars, len(text))
        combo = m.group(1).strip() + " " + text[m.end():end].strip()[:body_chars]
        blocks.append((m.start(), combo))

    for i in range(len(blocks)):
        prior = [
            j for j in range(i)
            if difflib.SequenceMatcher(None, blocks[i][1], blocks[j][1]).ratio() > threshold
        ]
        if len(prior) >= min_prior:
            return blocks[i][0], f"헤딩 {prior[0]}~{i}"
    return None


def _near_dup(s: str, pool: list[str], threshold: float) -> bool:
    for p in pool:
        sm = difflib.SequenceMatcher(None, s, p)
        if sm.real_quick_ratio() >= threshold and sm.quick_ratio() >= threshold and sm.ratio() >= threshold:
            return True
    return False


def remove_duplicate_content(text: str, **kwargs) -> str:
    result, removed = _dedupe(text, **kwargs)
    if removed:
        print(f"[decoding] 중복 섹션·문장 {len(removed)}곳 제거, {len(text) - len(result)}자 뺌", file=sys.stderr)
    return result


def _dedupe(text: str, threshold: float = 0.85, section_dup_ratio: float = 0.5,
            min_run: int = 3, min_len: int = 30) -> tuple[str, list[tuple[str, str]]]:
    """앞에서 이미 쓴 내용을 한두 번 더 베낀 부분만 빼고, 그 뒤의 새 내용은 남긴다.

    trim_runaway_repetition의 탐지기들은 같은 문장·섹션이 세 번 이상 나와야 걸려서,
    섹션 하나를 통째로 한 번 더 쓰는 경우(output/2026-11-13 macro.md, 2026-12-05
    발견)는 두 벌이 그대로 남는다. 이런 건 끝없는 루프가 아니라 국소적인 중복이라
    그 뒤를 전부 자르면 멀쩡한 새 섹션까지 날아간다(과거 산출물 41개에 시험했을 때
    잘릴 부분의 대부분이 새 내용인 파일이 여럿이었음). 그래서 자르지 않고 뺀다:
    1. "### " 섹션의 문장 절반 이상이 앞 내용과 거의 같으면 그 섹션을 통째로 뺀다.
    2. 남은 섹션 안에서는 앞 내용과 거의 같은 문장이 min_run개 이상 연달아 나오는
       구간만 뺀다 (한 문장 반복은 요약·강조일 수 있어서 둔다).
    표 행("|")과 짧은 줄(min_len 미만)은 비교에서 뺀다."""
    starts = [m.start() for m in re.finditer(r"^#{3,6}\s", text, re.MULTILINE)]
    bounds = [0] + starts + [len(text)]
    chunks = [text[a:b] for a, b in zip(bounds, bounds[1:]) if b > a]

    seen: list[str] = []
    out = []
    removed: list[tuple[str, str]] = []  # (종류, 뺀 텍스트) — 검증용
    for k, chunk in enumerate(chunks):
        spans, pos = [], 0
        for s in re.split(r"(?<=[.!?])\s+|\n+", chunk):
            st = s.strip()
            if not st:
                continue
            idx = chunk.find(st, pos)
            spans.append((idx, idx + len(st), st))
            pos = idx + len(st)
        # (시작, 끝, 문장, 앞 섹션과 중복, 앞 섹션 또는 같은 섹션 앞부분과 중복)
        subs, local = [], []
        for a, b, s in spans:
            if len(s) < min_len or s.startswith("|"):
                continue
            prev_sec = _near_dup(s, seen, threshold)
            subs.append((a, b, s, prev_sec, prev_sec or _near_dup(s, local, threshold)))
            local.append(s)

        # 섹션 통째 삭제는 "앞 섹션"과의 중복만 센다 — 같은 섹션 안의 중복까지 세면
        # 첫 사본이 든 섹션 자체가 지워진다. 소제목 한 줄뿐인 섹션은 빼지 않는다 —
        # 그 아래 "####" 하위 섹션들이 엉뚱한 상위 제목 밑으로 붙어버린다. 딱 절반만 겹치는
        # 섹션은 나머지 절반이 새 내용일 수 있어 통째로 빼지 않고 아래 문장 덩어리 규칙에 맡긴다.
        if k > 0 and len(subs) >= 2 and sum(x[3] for x in subs) / len(subs) > section_dup_ratio:
            seen.extend(local)
            removed.append(("섹션", chunk))
            continue

        cuts, run = [], []
        for a, b, s, _, dup in subs + [(0, 0, "", False, False)]:
            if dup:
                run.append((a, b))
            else:
                if len(run) >= min_run:
                    cuts.append((run[0][0], run[-1][1]))
                run = []
        for a, b in reversed(cuts):
            removed.append(("문장", chunk[a:b]))
            chunk = chunk[:a] + chunk[b:]
        seen.extend(local)
        out.append(chunk)

    if not removed:
        return text, []
    return re.sub(r"\n{3,}", "\n\n", "".join(out)), removed


_HANGUL_RE = re.compile(r"[가-힣]")
_HAN_RE = re.compile(r"[一-鿿]")
_LATIN_RE = re.compile(r"[A-Za-z]")


def _is_table_block(block: str) -> bool:
    lines = [l for l in block.strip().split("\n") if l.strip()]
    if not lines:
        return False
    return sum(1 for l in lines if l.strip().startswith("|")) / len(lines) > 0.5


def _is_heading_only_block(block: str) -> bool:
    lines = [l for l in block.strip().split("\n") if l.strip()]
    return len(lines) == 1 and lines[0].strip().startswith("#")


def _language_drift_cutoff(text: str, min_chinese_chars: int = 10, min_body_len: int = 120, max_hangul_ratio: float = 0.1):
    """한국어로만 쓰라고 지시했는데, repetition_penalty를 피하려는 듯 같은 내용을
    중국어/영어로 통째로 다시 쓰거나 중국어로 단어를 계속 이어붙이는 경우를 찾는다
    (output/2026-11-05 sector.md: "## [能源/POWER] ..." 중국어 제목 + 이미 한국어로
    쓴 스페이스X-퀄컴 단락을 영어로 또 쓴 사례. output/2026-11-03 strategy.md:
    "...Risk担忧·...Risk担忧·..." 식 중국어 단어 나열 반복. output/2026-10-30
    bond.md: "foreigners가 buy treasuries futures를..." 식 영한 혼용 비문).

    표(마크다운 테이블)와 출처 인용(">")은 영어 고유명사·티커가 정상적으로 섞이는
    곳이라 제외한다. 헤딩 한 줄만 있는 블록도 "Risk-On/Risk-Off" 같은 영어 혼용
    제목이 흔해서 영어 판정(B)에서는 빼지만, 한자가 다량 섞인 건 헤딩이라도 위
    사례처럼 명백히 이상하므로 중국어 판정(A)에서는 헤딩도 그대로 본다."""
    blocks = []
    pos = 0
    for part in re.split(r"(\n{2,})", text):
        if not part.startswith("\n"):
            blocks.append((pos, part))
        pos += len(part)

    for start, block in blocks:
        stripped = block.strip()
        if not stripped or _is_table_block(block) or stripped.startswith(">"):
            continue
        hangul = len(_HANGUL_RE.findall(block))
        han = len(_HAN_RE.findall(block))
        latin = len(_LATIN_RE.findall(block))

        if han >= min_chinese_chars and han > hangul:
            return start, f"중국어 드리프트(한자 {han}자): {stripped[:30]}..."

        if _is_heading_only_block(block) or len(stripped) < min_body_len:
            continue
        letters = hangul + han + latin
        if letters == 0:
            continue
        ratio = hangul / letters
        if ratio < max_hangul_ratio:
            return start, f"영어 드리프트(한글 비율 {ratio:.0%}): {stripped[:30]}..."
    return None


def trim_runaway_repetition(text: str, dedupe: bool = True) -> str:
    """repetition_penalty로도 못 막는 디코딩 degenerate loop을 감지해서, 반복이
    시작되는 지점에서 잘라낸다.

    세 가지 방식을 같이 쓴다 (2026-11-01/2026-11-07, 운영 로그로 필요성 확인):
    1. 문장 단위 근접중복 (`_sentence_loop_cutoff`) — 마침표로 끝나는 서술문 반복.
    2. 헤딩 단위 반복 (`_heading_loop_cutoff`) — 불릿 목록처럼 마침표 없이
       "### 소제목" 아래 본문이 통째로 재생성되는 경우. 1번만으로는 마침표가
       없는 불릿 반복을 못 잡아서 추가함 (output/2026-11-02 테스트에서 발견).
    3. 언어 드리프트 (`_language_drift_cutoff`) — 같은 내용을 중국어/영어로
       다시 쓰는 경우. 1·2번은 "같은 언어로 쓰인 문장/헤딩"끼리만 비교해서
       언어가 바뀌면 전혀 못 잡는다 (output/2026-11-05 sector.md에서 발견).
    셋 중 더 일찍(앞쪽에서) 반복이 시작된 지점을 기준으로 자른다.
    그 다음 remove_duplicate_content로 두 벌 남은 섹션·문장 덩어리를 뺀다 (2026-12-05).

    no_repeat_ngram_size로 생성 자체를 막아봤으나 비문/가비지 출력으로 더 나쁘게
    터져서, 생성은 그대로 두고 후처리로 걸러내는 쪽을 택함."""
    candidates = [
        r for r in (_sentence_loop_cutoff(text), _heading_loop_cutoff(text), _language_drift_cutoff(text)) if r
    ]
    if not candidates:
        return remove_duplicate_content(text) if dedupe else text

    cut_at, desc = min(candidates, key=lambda c: c[0])
    cut = text[:cut_at].rstrip()
    print(f"[decoding] 반복 루프 감지({desc}), {len(text) - len(cut)}자 잘라냄", file=sys.stderr)
    return remove_duplicate_content(cut) if dedupe else cut


if __name__ == "__main__":
    print(ask_local("1+1은 몇이야? 숫자만 답해."))
