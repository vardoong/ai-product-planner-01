import re

REFUND_PERIOD = re.compile(
    r"(?:환불(?:금(?:액)?)?|입금|반환|환급)\s*(?:의\s*)?"
    r"(?:(?:처리|완료|예상|소요)\s*)*(?:기간|시간|일정|기한|일수|시점|날짜)"
    r"|(?:환불|입금|반환|환급)(?:까지)?\s*(?:얼마나|언제|며칠|몇\s*(?:일|시간))"
)
TIME_VALUE = (
    r"(?:\d+|[한두세네다섯여섯일이삼사오육칠팔구십]+)\s*(?:영업일|일|시간|분|주|개월|초)"
    r"|즉시|당일|\[수치\]"
)
DURATION = re.compile(TIME_VALUE)
REFUND_COMPLETION = re.compile(
    r"(?:환불|입금|반환|환급)(?:금(?:액)?)?(?:이|은|는|을|를)?\s*"
    r"(?:(?:처리|완료|입금)(?:까지|에)\s*)?(?:(?:최대|평균|약|보통)\s*)?"
    rf"(?:{TIME_VALUE})\s*(?:(?:이내|안|내|이후|후)\s*)?(?:에|로|이|가)?\s*"
    r"(?:처리|완료|입금|반환|지급|소요|걸리|걸린)"
)
REFUND_PAYOUT = re.compile(
    r"(?:\d+\s*(?:영업일|일|시간|분|주|개월)\s*(?:이내|내)(?:에)?|즉시|당일에)\s*"
    r"(?:전액\s*)?(?:환불|입금|반환|환급)(?!\s*(?:안내|문구|정보|표시|여부|조건))"
)
UNCONFIRMED = re.compile(r"미정|미확인|명시되지|기재되지|확인\s*필요|정해지지|\[수치\]")
QUESTION = "환불 처리 기간은 얼마이며, 안내에 포함할 수 있나요?"
TIMING_CLAUSE = re.compile(
    r"(?P<separator>(?<=[.!?。！？])\s+|\s+그리고\s+|\s+또한\s+|,\s*|(?<=하고)\s+)"
    r"(?P<clause>(?:결제\s*)?(?:환불|입금|반환|환급)\s*(?:처리\s*|소요\s*)*"
    r"(?:기간|시간|일정|기한|일수)(?:도|을|를|은|는|이|가)?\s*"
    r"(?:(?:안내에\s*포함할지|넣을지)(?:도)?\s*)?"
    r"(?:확인해\s*(?:줘|주세요)|알려\s*(?:줘|주세요))[.!?。！？]?)\s*$"
)


class UnconfirmedRefundTiming(ValueError):
    pass


def mentions_refund_timing(text: str) -> bool:
    return bool(
        REFUND_PERIOD.search(text)
        or REFUND_PAYOUT.search(text)
        or REFUND_COMPLETION.search(text)
    )


def specifies_refund_timing(text: str) -> bool:
    timing_section = False
    for line in re.split(r"(?<=[.!?。！？])\s+|\n+", text):
        if line.lstrip().startswith("#"):
            timing_section = mentions_refund_timing(line)
        if UNCONFIRMED.search(line) or line.rstrip().endswith(("?", "？")):
            continue
        if mentions_refund_timing(line) and DURATION.search(line):
            return True
        if timing_section and DURATION.match(line.strip()):
            return True
    return False


def policy_has_refund_timing(policies: list[dict]) -> bool:
    return any(specifies_refund_timing(policy.get("body", "")) for policy in policies)


def confirmed_refund_request(request: str) -> str:
    """Leave a separate trailing question about unavailable timing to the app."""
    match = TIMING_CLAUSE.search(request)
    if match is None:
        return request
    scope = request[:match.start()].rstrip()
    return scope[:-2] + "해 주세요." if scope.endswith("하고") else scope
