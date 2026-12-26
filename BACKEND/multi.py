"""Conservative source-by-source comparison. Never synthesize an uncited answer."""
from collections import defaultdict
import re
from decimal import Decimal, InvalidOperation

# Match only standalone numeric expressions. A shared normalized sentence with
# exactly one differing numeric expression is a *possible* disagreement, not entailment.
NUMBER = re.compile(r"(?<![\w.])[-+]?\d+(?:,\d{3})*(?:\.\d+)?(?!\w|[.,]\d)")

def numeric_template(quote):
    quote = " ".join(quote.casefold().split())
    matches = list(NUMBER.finditer(quote))
    if len(matches) != 1:
        return None
    match = matches[0]
    try:
        value = Decimal(match.group().replace(",", ""))
    except InvalidOperation:
        return None
    template = quote[:match.start()] + "<value>" + quote[match.end():]
    if len(template.split()) < 3:
        return None
    return template, value

def possible_differences(groups):
    """Flag only comparable literal single-number passages; don't infer conflicts."""
    by_template = defaultdict(list)
    for group in groups:
        if group["status"] != "evidence":
            continue
        for source in group["sources"]:
            parsed = numeric_template(source["quote"])
            if parsed is not None:
                template, value = parsed
                by_template[template].append((value, source))
    flags = []
    for items in by_template.values():
        if len({v for v, _ in items}) > 1 and len({s["document_id"] for _, s in items}) > 1:
            flags.append({"kind": "possible_numeric_difference", "message": "Similar passages report different numbers. Check dates, units and context; this is not a verified contradiction.", "sources": [s for _, s in items]})
    return flags
