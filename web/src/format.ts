export function money(value: number, digits = 0): string {
  const sign = value < 0 ? "-" : "";
  const absolute = Math.abs(value);
  return (
    sign +
    "$" +
    absolute.toLocaleString("en-US", {
      minimumFractionDigits: digits,
      maximumFractionDigits: digits,
    })
  );
}

export function signedMoney(value: number, digits = 0): string {
  if (value > 0) return "+" + money(value, digits);
  return money(value, digits);
}

export function percent(value: number, digits = 1): string {
  return (value * 100).toFixed(digits) + "%";
}

export function roiText(value: number | null): string {
  if (value === null || !Number.isFinite(value)) return "n/a";
  const points = value * 100;
  const body = Math.abs(points).toFixed(0) + "%";
  if (points > 0) return "+" + body;
  if (points < 0) return "-" + body;
  return body;
}

export function count(value: number): string {
  return value.toLocaleString("en-US");
}

export function tone(value: number): "pos" | "neg" | "flat" {
  if (value > 0.5) return "pos";
  if (value < -0.5) return "neg";
  return "flat";
}
