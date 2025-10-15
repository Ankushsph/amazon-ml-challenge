import re
from typing import Tuple

UNIT_TO_MULTIPLIER = {
	"count": 1.0,
	"piece": 1.0,
	"pcs": 1.0,
	"pack": 1.0,
	"packs": 1.0,
	"dozen": 12.0,
	"dozens": 12.0,
	"pair": 2.0,
	"pairs": 2.0,
	"triple": 3.0,
	"quad": 4.0,
	"ounce": 1.0,
	"oz": 1.0,
	"fl oz": 1.0,
	"pound": 16.0,
	"lb": 16.0,
	"lbs": 16.0,
	"kilogram": 35.274,
	"kg": 35.274,
	"gram": 0.035274,
	"g": 0.035274,
	"milliliter": 0.033814,
	"ml": 0.033814,
	"liter": 33.814,
	"l": 33.814,
}

_UNIT_PATTERN = re.compile(
	r"(?i)(?P<value>\d+(?:[\./]\d+)?)(?:\s*[xX]\s*(?P<count>\d+))?\s*(?P<unit>dozens?|pairs?|pcs?|pieces?|pack|packs|ounce|oz|fl\s*oz|pounds?|lbs?|kilograms?|kg|grams?|g|milliliters?|ml|liters?|l|count)?"
)


def parse_quantity_fields(catalog_content: str) -> Tuple[float, str]:
	if not isinstance(catalog_content, str) or not catalog_content:
		return 1.0, "count"
	text = catalog_content.replace("\n", " ").lower()
	best_value = None
	best_unit = None
	for match in _UNIT_PATTERN.finditer(text):
		try:
			value_str = match.group("value").replace("/", ".")
			value = float(value_str)
		except Exception:
			continue
		count = match.group("count")
		if count:
			value *= float(count)
		unit = match.group("unit") or "count"
		unit = unit.replace(" ", "")
		if unit in {"ounce", "oz", "pound", "lb", "lbs", "gram", "g", "kilogram", "kg"}:
			canonical_unit = "oz"
		elif unit.replace(" ", "") in {"floz", "ml", "liter", "l", "milliliter"}:
			canonical_unit = "fl oz"
		else:
			canonical_unit = "count"
		best_value = value
		best_unit = canonical_unit
	if best_value is None:
		return 1.0, "count"
	return float(best_value), best_unit


def compute_scalar_value(catalog_content: str) -> float:
	value, _ = parse_quantity_fields(catalog_content)
	return max(1e-3, float(value))
