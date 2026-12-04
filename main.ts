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
  let guided = false;
  let budget = 80_000_000;
  let remaining = 320_000_000;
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
      remaining -= end;
      budget -= end;
      if (budget < 0 || remaining < 0) return false;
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
      const prior = guided ? Math.max(.00001, Math.min(.99999, estimate[i])) : .5;
      const one = a * b * prior, zero = (1 - a) * (1 - b) * (1 - prior);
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
    // Restore line counts when testing the other side of a failed branch.
    const savedOdds = odds.slice();
    const cross = [Math.floor(chosen / width), height + chosen % width];
    const trial = grid.slice();
    trial[chosen] = value;
    const result = search(trial, cross);
    if (result || budget < 0 || remaining < 0) return result;
    odds.set(savedOdds);
    grid[chosen] = 3 - value;
    return search(grid, cross);
  }

  // Each line sends its crossing lines a likelihood for each cell, excluding
  // the incoming likelihood at that cell to avoid immediately counting it twice.
  const estimate = new Float64Array(width*height);
  function infer(damping: number, threshold: number, reinforcement = 0, decimate = false) {
    const grid = new Int8Array(width * height);
    const pins = new Int8Array(grid.length);
    const messages = [new Float64Array(grid.length).fill(.5), new Float64Array(grid.length).fill(.5)];
    for (let round = 0; round < (decimate ? 320 : 90); round++) {
      for (let id = 0; id < lines.length; id++) {
        const {cells, count, empty, filled} = lines[id];
        const axis = Number(id >= height), incoming = messages[1-axis], outgoing = messages[axis];
        const end = count*cells.length;
        remaining -= end;
        if (remaining < 0) return;
        const evidence = new Float64Array(cells.length);
        for(let i=0;i<cells.length;i++){
          const cell=cells[i], a=incoming[cell], b=outgoing[cell];
          const ratio=Math.pow((a*b+.000001)/((1-a)*(1-b)+.000001),reinforcement*Math.min(1,round/60));
          evidence[i]=pins[cell] ? pins[cell]-1 : reinforcement ? Math.max(.00001,Math.min(.99999,a*ratio/(1-a+a*ratio))) : a;
        }
        forward.fill(0, 0, end+count);
        forward[0] = 1;
        for (let i = 0; i < cells.length; i++) {
          const p = evidence[i], next = (i+1)*count;
          for (let s = 0; s < count; s++) {
            const f = forward[next-count+s];
            if (empty[s]>=0) forward[next+empty[s]] += f*(1-p);
            if (filled[s]>=0) forward[next+filled[s]] += f*p;
          }
        }
        backward.fill(0,end,end+count);
        backward[end+count-1]=1;
        if(count>1) backward[end+count-2]=1;
        for(let i=cells.length-1;i>=0;i--){
          const cell=cells[i], p=evidence[i], next=(i+1)*count;
          let one=0, zero=0;
          for(let s=0;s<count;s++){
            const a=empty[s]<0?0:backward[next+empty[s]];
            const b=filled[s]<0?0:backward[next+filled[s]];
            const f=forward[next-count+s];
            zero+=f*a;
            one+=f*b;
            backward[next-count+s]=a*(1-p)+b*p;
          }
          if (one+zero===0) return;
          const target=Math.max(.00001,Math.min(.99999,one/(one+zero)));
          outgoing[cell]=damping*outgoing[cell]+(1-damping)*target;
        }
      }
      if(round<10 || round%5!==0) continue;
      for(let i=0;i<grid.length;i++){
        const a=messages[0][i], b=messages[1][i];
        const prob=a*b/(a*b+(1-a)*(1-b));
        estimate[i]=prob;
        grid[i]=prob>1-threshold?2:prob<threshold?1:0;
      }
      const priorBudget=budget;
      budget=8_000_000;
      const result=search(grid.slice(),opened);
      budget=priorBudget;
      if(result) return result;
      if (round >= 25 && round % 15 === 10) {
        const bad = lines.map(({cells}, id) => {
          const runs = [];
          let length = 0;
          for (const cell of cells) {
            if (estimate[cell] > .5) length++;
            else if (length) { runs.push(length); length = 0; }
          }
          if (length) runs.push(length);
          return runs.length !== clues[id].length || runs.some((v,i)=>v!==clues[id][i]);
        });
        for (const radius of [0,2,5]) {
          const near = bad.map((_,id)=>bad.slice(Math.max(id<height?0:height,id-radius),Math.min(id<height?height:lines.length,id+radius+1)).some(Boolean));
          const repair = grid.slice();
          for(let i=0;i<repair.length;i++) {
            if(near[Math.floor(i/width)] && near[height+i%width]) repair[i]=0;
          }
          budget=15_000_000;
          const fixed=search(repair,opened);
          budget=priorBudget;
          if(fixed) return fixed;
        }
      }
      if(decimate && round>=20){
        const order=Array.from(grid.keys()).filter(i=>!pins[i]).sort((a,b)=>Math.abs(estimate[b]-.5)-Math.abs(estimate[a]-.5));
        const take=Math.max(1,Math.floor(order.length*.075));
        for(const i of order.slice(0,take)) pins[i]=estimate[i]>.5?2:1;
      }
    }
  }

  const initial = infer(.25,.005) ?? infer(.55,.0001,0,true) ?? infer(.45,.00001,.08,true) ?? search(new Int8Array(width*height), opened);
  if(initial) return initial;
  // A separate work allowance guarantees the recovery search can expand nodes.
  guided = true;
  remaining = 160_000_000;
  for (const tolerance of [1e-8, 1e-12, 0]) {
    const partial = Int8Array.from(estimate, p => p < tolerance ? 1 : 1-p < tolerance ? 2 : 0);
    budget = 52_000_000;
    const recovered = search(partial, opened);
    if (recovered) return recovered;
  }
  return best;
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
