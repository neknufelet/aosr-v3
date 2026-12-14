/* 比較頁與結果頁共用的頻響圖色票、線型與座標軸。 */
const css = (name, fallback) => getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;
const FREQUENCY_COLORS = {left: css("--c1", "#6fa8dc"), right: css("--c2", "#ef8a2e")};
const FREQUENCY_DASH = [8, 5];

function frequencyAxis() {
  const grid = css("--line", "#363b40");
  return {stroke: css("--soft", "#a0a7ad"), grid: {stroke: grid, width: 1}, ticks: {stroke: grid, width: 1}};
}

function frequencyStroke(role) {
  return FREQUENCY_COLORS[role] ?? css("--soft", "#a0a7ad");
}
