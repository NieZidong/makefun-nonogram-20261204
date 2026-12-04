import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

function solve(width: number, height: number, clues: number[][]) {
  const lines = clues.map((clue, index) => {
    const row = index < height;
    const cells = Array.from({ length: row ? width : height }, (_, i) =>
      row ? index * width + i : i * width + index - height);
    const empty = [-1], filled = [-1];
    let state = 0;
    for (const length of clue) {
      empty[state] = state;
      for (let i = 0; i < length; i++) {
        filled[state] = ++state;
        empty.push(-1);
        filled.push(-1);
      }
      empty[state] = state + 1;
      state++;
      empty.push(-1);
      filled.push(-1);
    }
    empty[state] = state;
    return { cells, empty, filled, count: state + 1 };
  });
  const span = Math.max(width, height) + 2;
  const forward = new Float64Array(span * span);
  const backward = new Float64Array(span * span);
  const odds = new Float64Array(width * height * 2);
  const opened = lines.map((_, i) => i);
  let budget = 80_000_000;
  let best = new Int8Array(width * height);
  let bestUnknown = best.length + 1;

  function propagate(grid: Int8Array, dirty: number[]): boolean {
    const queue = dirty.slice();
    const pending = new Uint8Array(lines.length);
    for (const i of queue) pending[i] = 1;
    for (let head = 0; head < queue.length; head++) {
      const id = queue[head];
      pending[id] = 0;
      const { cells, empty, filled, count } = lines[id];
      const end = cells.length * count;
      budget -= end;
      if (budget < 0) return false;
      forward.fill(0, 0, end + count);
      forward[0] = 1;
      for (let i = 0; i < cells.length; i++) {
        const value = grid[cells[i]], here = i * count, next = here + count;
        for (let s = 0; s < count; s++) {
          const ways = forward[here + s];
          if (!ways) continue;
          if (value !== 2 && empty[s] >= 0) forward[next + empty[s]] += ways;
          if (value !== 1 && filled[s] >= 0) forward[next + filled[s]] += ways;
        }
      }
      const total = forward[end + count - 1] + (count > 1 ? forward[end + count - 2] : 0);
      if (!total) return false;
      backward.fill(0, end, end + count);
      backward[end + count - 1] = 1;
      if (count > 1) backward[end + count - 2] = 1;
      for (let i = cells.length - 1; i >= 0; i--) {
        const cell = cells[i], value = grid[cell], here = i * count, next = here + count;
        let zeros = 0, ones = 0;
        for (let s = 0; s < count; s++) {
          const zero = value !== 2 && empty[s] >= 0 ? backward[next + empty[s]] : 0;
          const one = value !== 1 && filled[s] >= 0 ? backward[next + filled[s]] : 0;
          backward[here + s] = zero + one;
          zeros += forward[here + s] * zero;
          ones += forward[here + s] * one;
        }
        if (value) continue;
        odds[cell * 2 + Number(id >= height)] = ones / total;
        if (zeros && ones) continue;
        grid[cell] = zeros ? 1 : 2;
        const cross = id >= height ? Math.floor(cell / width) : height + cell % width;
        if (!pending[cross]) {
          pending[cross] = 1;
          queue.push(cross);
        }
      }
    }
    return true;
  }

  function search(grid: Int8Array, dirty: number[]): Int8Array | undefined {
    if (!propagate(grid, dirty)) return;
    let chosen = -1, confidence = -1, value = 0, unknown = 0;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i]) continue;
      unknown++;
      const a = odds[i * 2], b = odds[i * 2 + 1];
      const one = a * b, zero = (1 - a) * (1 - b);
      const strength = Math.abs(one - zero) / (one + zero);
      if (strength > confidence) {
        chosen = i;
        confidence = strength;
        value = one > zero ? 2 : 1;
      }
    }
    if (!unknown) return grid;
    if (unknown < bestUnknown) {
      bestUnknown = unknown;
      best = grid.slice();
    }
    // A previous branch can change the shared line statistics. Both affected
    // lines are propagated again whenever a speculative cell is assigned.
    const cross = [Math.floor(chosen / width), height + chosen % width];
    const trial = grid.slice();
    trial[chosen] = value;
    const result = search(trial, cross);
    if (result || budget < 0) return result;
    grid[chosen] = 3 - value;
    return search(grid, cross);
  }

  return search(best.slice(), opened) ?? best;
}

const input = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const output = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(input).sort()) {
  const [header, ...rows] = readFileSync(join(input, id, 'puzzle.txt'), 'utf8').trim().split(/\r?\n/);
  const [width, height] = header.trim().split(/\s+/).map(Number);
  const clues = rows.map(row => row.trim() === '0' ? [] : row.trim().split(/\s+/).map(Number));
  const grid = solve(width, height, clues);
  let answer = '';
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) answer += grid[y * width + x] === 2 ? '#' : '.';
    answer += '\n';
  }
  mkdirSync(join(output, id), { recursive: true });
  writeFileSync(join(output, id, 'solution.txt'), answer);
}
