// Nonogram solver: exact DP line solving, constraint propagation to a fixed
// point, full probing to a fixed point (every unknown cell tried both ways
// with propagation; a value that contradicts forces the other), then
// deterministic depth-first search — branching over a whole line's
// placements when one of the most constrained lines has few of them left,
// over a single cell otherwise — with the search budgeted by a fixed node
// count (never by the wall clock, so two runs of the same set write
// byte-identical answers).
//
// Run: node /bot/main.ts  (reads /input/<id>/puzzle.txt, writes
// /output/<id>/solution.txt). Local dev:
//   MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
//
// A cell is UNKNOWN (-1), EMPTY (0) or FILLED (1). A line is solved exactly:
// two dynamic programs over its clue blocks decide, for every cell, whether
// a consistent placement can leave it empty and whether one can fill it;
// a cell forced one way in every consistent placement is fixed. When no line
// can force anything any more, the search branches on the unknown cell whose
// row and column together have the fewest unknowns left, filled first.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

type Clue = number[];

interface Puzzle {
  width: number;
  height: number;
  rows: Clue[];
  cols: Clue[];
}

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;

// Total search nodes shared by the whole set of 10 instances. One node is
// one propagation pass (a search step or one probing trial); the count is
// the only budget, so the run is deterministic and independent of machine
// speed. Each instance's share depends on its area: the small and medium
// puzzles are the ones this solver can finish, so they get enough nodes to
// probe and search, while the big ones get a small share to confirm they
// are hard without burning the wall on them.
function budgetFor(p: Puzzle): number {
  const area = p.width * p.height;
  if (area <= 1000) return 3000;
  if (area <= 2500) return 30000;
  return 4000;
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string): Clue =>
    l.trim() === '0' ? [] : l.trim().split(' ').map(Number);
  return {
    width: width!,
    height: height!,
    rows: lines.slice(1, 1 + height!).map(clue),
    cols: lines.slice(1 + height!, 1 + height! + width!).map(clue),
  };
}

// Scratch buffers for solveLine's DP tables, reused across calls instead
// of allocating fresh arrays per line solve. solveLine is never re-entered
// (propagate calls it sequentially), so one set is safe. The used region
// is zeroed on entry because the DP reads a few cells before writing them
// (e.g. pref[0][b>0] must be 0), and a stale buffer would corrupt it.
let scratchPref = new Uint8Array(0);
let scratchSuff = new Uint8Array(0);
let scratchEmptyPref = new Int32Array(0);
let scratchCanEmpty = new Uint8Array(0);
let scratchCanFill = new Uint8Array(0);

function ensureScratch(n: number, w: number): void {
  if (scratchPref.length < (n + 2) * w) {
    scratchPref = new Uint8Array((n + 2) * w);
    scratchSuff = new Uint8Array((n + 2) * w);
  }
  if (scratchEmptyPref.length < n + 1) scratchEmptyPref = new Int32Array(n + 1);
  if (scratchCanEmpty.length < n) {
    scratchCanEmpty = new Uint8Array(n);
    scratchCanFill = new Uint8Array(n);
  }
}

// Solve one line exactly. `known` holds -1/0/1 per cell. Returns a fresh
// array with newly forced cells filled in, or null when no placement of the
// clue blocks is consistent with the known cells.
function solveLine(known: Int8Array, clue: Clue): Int8Array | null {
  const n = known.length;
  const k = clue.length;
  const w = k + 1;
  ensureScratch(n, w);
  const pref = scratchPref.subarray(0, (n + 1) * w);
  const suff = scratchSuff.subarray(0, (n + 2) * w);
  const emptyPref = scratchEmptyPref.subarray(0, n + 1);
  pref.fill(0);
  suff.fill(0);
  emptyPref.fill(0);
  const canEmpty = scratchCanEmpty.subarray(0, n);
  const canFill = scratchCanFill.subarray(0, n);
  canEmpty.fill(0);
  canFill.fill(0);
  for (let i = 0; i < n; i++) {
    emptyPref[i + 1] = emptyPref[i] + (known[i] === EMPTY ? 1 : 0);
  }
  // Range [a, b) holds no known-empty cell.
  const cellsOk = (a: number, b: number): boolean =>
    emptyPref[b] - emptyPref[a] === 0;
  const prefAt = (i: number, b: number): number =>
    i < 0 ? (b === 0 ? 1 : 0) : pref[i * w + b]!;
  const suffAt = (i: number, b: number): number =>
    i > n ? (b === k ? 1 : 0) : suff[i * w + b]!;

  // pref[i][b]: the first b blocks fit inside cells [0, i).
  pref[0] = 1;
  for (let i = 1; i <= n; i++) {
    pref[i * w] = pref[(i - 1) * w]! && known[i - 1] !== FILLED ? 1 : 0;
    for (let b = 1; b <= k; b++) {
      const len = clue[b - 1]!;
      let v = 0;
      if (known[i - 1] !== FILLED && pref[(i - 1) * w + b]) v = 1;
      if (!v && i >= len && cellsOk(i - len, i)) {
        const before = i - len;
        if (
          (before === 0 || known[before - 1] !== FILLED) &&
          prefAt(before - 1, b - 1)
        ) {
          v = 1;
        }
      }
      pref[i * w + b] = v;
    }
  }
  // suff[i][b]: blocks b..k-1 fit inside cells [i, n).
  for (let b = 0; b <= k; b++) {
    suff[n * w + b] = b === k ? 1 : 0;
    suff[(n + 1) * w + b] = b === k ? 1 : 0;
  }
  for (let i = n - 1; i >= 0; i--) {
    suff[i * w + k] = suff[(i + 1) * w + k]! && known[i] !== FILLED ? 1 : 0;
    for (let b = k - 1; b >= 0; b--) {
      const len = clue[b]!;
      let v = 0;
      if (known[i] !== FILLED && suff[(i + 1) * w + b]) v = 1;
      if (!v && i + len <= n && cellsOk(i, i + len)) {
        const after = i + len;
        if (
          (after === n || known[after] !== FILLED) &&
          suffAt(after + 1, b + 1)
        ) {
          v = 1;
        }
      }
      suff[i * w + b] = v;
    }
  }
  if (!pref[n * w + k]) return null;

  // canEmpty[i]: some consistent placement leaves cell i empty.
  // canFill[i]: some consistent placement fills cell i (as part of a block).
  for (let i = 0; i < n; i++) {
    if (known[i] === FILLED) continue;
    for (let b = 0; b <= k; b++) {
      if (pref[i * w + b] && suff[(i + 1) * w + b]) {
        canEmpty[i] = 1;
        break;
      }
    }
  }
  for (let b = 0; b < k; b++) {
    const len = clue[b]!;
    for (let s = 0; s + len <= n; s++) {
      if (s > 0 && known[s - 1] === FILLED) continue;
      if (!cellsOk(s, s + len)) continue;
      const e = s + len;
      if (e < n && known[e] === FILLED) continue;
      if (s === 0 ? b !== 0 : !prefAt(s - 1, b)) continue;
      if (e === n ? b + 1 !== k : !suffAt(e + 1, b + 1)) continue;
      for (let j = s; j < e; j++) canFill[j] = 1;
    }
  }

  const out = Int8Array.from(known);
  for (let i = 0; i < n; i++) {
    if (known[i] !== UNKNOWN) continue;
    if (canFill[i] && !canEmpty[i]) out[i] = FILLED;
    else if (canEmpty[i] && !canFill[i]) out[i] = EMPTY;
    else if (!canFill[i] && !canEmpty[i]) return null;
  }
  return out;
}

// Propagate line solving over the whole grid with a worklist: only lines
// crossed by a newly forced cell are re-solved. `seedRows`/`seedCols` name
// the lines to start from (null = all lines, used at the root); a search
// node seeds only the guessed cell's row and column, so a node costs a
// handful of line solves instead of the whole grid. Returns 1 when every
// cell is known, -1 on contradiction, 0 when stalled with unknowns left.
function propagate(
  grid: Int8Array,
  p: Puzzle,
  seedRows: number[] | null,
  seedCols: number[] | null,
): number {
  const { width, height } = p;
  const rowQ: number[] = [];
  const colQ: number[] = [];
  const rowIn = new Uint8Array(height);
  const colIn = new Uint8Array(width);
  const rows0 = seedRows ?? Array.from({ length: height }, (_, r) => r);
  const cols0 = seedCols ?? Array.from({ length: width }, (_, c) => c);
  for (const r of rows0) {
    rowQ.push(r);
    rowIn[r] = 1;
  }
  for (const c of cols0) {
    colQ.push(c);
    colIn[c] = 1;
  }
  const line = new Int8Array(Math.max(width, height));
  let head = 0;
  let unknown = width * height;
  const countUnknown = (): number => {
    let u = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) u++;
    return u;
  };
  unknown = countUnknown();
  while (head < rowQ.length || head < colQ.length) {
    while (head < rowQ.length) {
      const r = rowQ[head++]!;
      rowIn[r] = 0;
      const off = r * width;
      for (let c = 0; c < width; c++) line[c] = grid[off + c]!;
      const solved = solveLine(line.subarray(0, width), p.rows[r]!);
      if (solved === null) return -1;
      for (let c = 0; c < width; c++) {
        if (grid[off + c] === UNKNOWN && solved[c] !== UNKNOWN) {
          grid[off + c] = solved[c]!;
          unknown--;
          if (!colIn[c]) {
            colQ.push(c);
            colIn[c] = 1;
          }
        }
      }
    }
    head = 0;
    rowQ.length = 0;
    while (head < colQ.length) {
      const c = colQ[head++]!;
      colIn[c] = 0;
      for (let r = 0; r < height; r++) line[r] = grid[r * width + c]!;
      const solved = solveLine(line.subarray(0, height), p.cols[c]!);
      if (solved === null) return -1;
      for (let r = 0; r < height; r++) {
        if (grid[r * width + c] === UNKNOWN && solved[r] !== UNKNOWN) {
          grid[r * width + c] = solved[r]!;
          unknown--;
          if (!rowIn[r]) {
            rowQ.push(r);
            rowIn[r] = 1;
          }
        }
      }
    }
    head = 0;
    colQ.length = 0;
  }
  return unknown === 0 ? 1 : 0;
}

interface SearchState {
  nodes: number;
  limit: number;
}

// A line is branched over as a whole when it has few consistent placements
// left; more than this, fall back to branching on a single cell.
const PLACEMENT_CAP = 32;

// Count tables for one line: pref[i][b] counts the ways to place the first
// b blocks inside cells [0, i), suff[i][b] the ways to place blocks b..k-1
// inside cells [i, n), both capped at cap. Used to pick the branching cell
// whose placements split most evenly.
function lineCounts(
  known: Int8Array,
  clue: Clue,
  cap: number,
): { pref: Float64Array; suff: Float64Array; total: number } {
  const n = known.length;
  const k = clue.length;
  const w = k + 1;
  const pref = new Float64Array((n + 1) * w);
  const suff = new Float64Array((n + 2) * w);
  const emptyPref = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) {
    emptyPref[i + 1] = emptyPref[i] + (known[i] === EMPTY ? 1 : 0);
  }
  const cellsOk = (a: number, b: number): boolean =>
    emptyPref[b] - emptyPref[a] === 0;
  pref[0] = 1;
  for (let i = 1; i <= n; i++) {
    pref[i * w] = known[i - 1] !== FILLED ? pref[(i - 1) * w]! : 0;
    for (let b = 1; b <= k; b++) {
      const len = clue[b - 1]!;
      let v = known[i - 1] !== FILLED ? pref[(i - 1) * w + b]! : 0;
      if (i >= len && cellsOk(i - len, i)) {
        const before = i - len;
        if (before === 0 || known[before - 1] !== FILLED) {
          v += before - 1 < 0 ? (b - 1 === 0 ? 1 : 0) : pref[(before - 1) * w + b - 1]!;
        }
      }
      pref[i * w + b] = Math.min(cap, v);
    }
  }
  for (let b = 0; b <= k; b++) {
    suff[n * w + b] = b === k ? 1 : 0;
    suff[(n + 1) * w + b] = b === k ? 1 : 0;
  }
  for (let i = n - 1; i >= 0; i--) {
    suff[i * w + k] = suff[(i + 1) * w + k]! && known[i] !== FILLED ? 1 : 0;
    for (let b = k - 1; b >= 0; b--) {
      const len = clue[b]!;
      let v = known[i] !== FILLED ? suff[(i + 1) * w + b]! : 0;
      if (i + len <= n && cellsOk(i, i + len)) {
        const after = i + len;
        if (after === n || known[after] !== FILLED) {
          v += suff[(after + 1) * w + b + 1]!;
        }
      }
      suff[i * w + b] = Math.min(cap, v);
    }
  }
  return { pref, suff, total: pref[n * w + k]! };
}

// Count the consistent placements of a line's clue blocks against its
// known cells, capped at cap + 1. Same recurrence as the line solver's
// prefix table, but counting placements instead of testing existence.
function countPlacements(known: Int8Array, clue: Clue, cap: number): number {
  const n = known.length;
  const k = clue.length;
  const w = k + 1;
  const cnt = new Float64Array((n + 1) * w);
  const emptyPref = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) {
    emptyPref[i + 1] = emptyPref[i] + (known[i] === EMPTY ? 1 : 0);
  }
  const cellsOk = (a: number, b: number): boolean =>
    emptyPref[b] - emptyPref[a] === 0;
  const cntAt = (i: number, b: number): number =>
    i < 0 ? (b === 0 ? 1 : 0) : cnt[i * w + b]!;
  cnt[0] = 1;
  for (let i = 1; i <= n; i++) {
    cnt[i * w] = known[i - 1] !== FILLED ? cnt[(i - 1) * w]! : 0;
    for (let b = 1; b <= k; b++) {
      const len = clue[b - 1]!;
      let v = known[i - 1] !== FILLED ? cnt[(i - 1) * w + b]! : 0;
      if (i >= len && cellsOk(i - len, i)) {
        const before = i - len;
        if (before === 0 || known[before - 1] !== FILLED) {
          v += cntAt(before - 1, b - 1);
        }
      }
      cnt[i * w + b] = Math.min(cap + 1, v);
    }
  }
  return cnt[n * w + k]!;
}

// Enumerate every consistent placement of a line's clue blocks (at most
// cap of them; null when there are more). Each placement is a full line of
// 0/1 values consistent with the known cells.
function enumeratePlacements(
  known: Int8Array,
  clue: Clue,
  cap: number,
): Int8Array[] | null {
  const n = known.length;
  const k = clue.length;
  const out: Int8Array[] = [];
  const cur = new Int8Array(n);
  const suffixSum = new Int32Array(k + 1);
  for (let b = k - 1; b >= 0; b--) suffixSum[b] = suffixSum[b + 1]! + clue[b]!;
  let aborted = false;
  const rec = (b: number, pos: number): void => {
    if (aborted) return;
    if (b === k) {
      for (let i = pos; i < n; i++) {
        if (known[i] === FILLED) return;
      }
      out.push(Int8Array.from(cur));
      if (out.length > cap) aborted = true;
      return;
    }
    const len = clue[b]!;
    // Blocks b+1.. still need their cells plus a separator after this one
    // and between each pair of them.
    const rest = suffixSum[b + 1]! + (k - b - 1);
    for (let s = pos; s + len + rest <= n; s++) {
      let ok = true;
      for (let j = pos; j < s; j++) {
        if (known[j] === FILLED) {
          ok = false;
          break;
        }
      }
      if (!ok) continue;
      for (let j = s; j < s + len; j++) {
        if (known[j] === EMPTY) {
          ok = false;
          break;
        }
      }
      if (!ok) continue;
      if (s + len < n && known[s + len] === FILLED) continue;
      for (let j = s; j < s + len; j++) cur[j] = 1;
      rec(b + 1, s + len + 1);
      for (let j = s; j < s + len; j++) cur[j] = 0;
      if (aborted) return;
    }
  };
  rec(0, 0);
  return aborted ? null : out;
}

// Copy one line of the grid into `buf` (row when isRow, column otherwise).
function copyLine(
  grid: Int8Array,
  p: Puzzle,
  isRow: boolean,
  index: number,
  buf: Int8Array,
): Int8Array {
  const { width, height } = p;
  if (isRow) {
    for (let c = 0; c < width; c++) buf[c] = grid[index * width + c]!;
    return buf.subarray(0, width);
  }
  for (let r = 0; r < height; r++) buf[r] = grid[r * width + index]!;
  return buf.subarray(0, height);
}

// Probe every unknown cell with full propagation: a value that contradicts
// forces the other value. Repeat rounds until a round forces too few cells
// to be worth another round, the grid is solved, it contradicts, or the
// node budget runs out. Probing is what cracks the puzzles that line
// solving alone leaves almost untouched: a single guess rarely contradicts
// on its own, but across the whole grid the contradictions add up, and
// each forced cell feeds the next round. Returns the propagate status
// (1 solved, -1 contradiction, 0 stalled).
function probeFixpoint(grid: Int8Array, p: Puzzle, st: SearchState): number {
  const { width, height } = p;
  const tryValue = (r: number, c: number, v: number): boolean => {
    if (st.nodes >= st.limit) return true; // out of budget: no information
    const g = grid.slice();
    g[r * width + c] = v;
    st.nodes++;
    return propagate(g, p, [r], [c]) !== -1;
  };
  let unknown = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknown++;
  for (let round = 0; round < 40; round++) {
    if (unknown === 0) return 1;
    if (st.nodes >= st.limit) return 0;
    const unknownAtStart = unknown;
    const forcedRows = new Set<number>();
    const forcedCols = new Set<number>();
    let forcedCount = 0;
    for (let r = 0; r < height; r++) {
      for (let c = 0; c < width; c++) {
        if (grid[r * width + c] !== UNKNOWN) continue;
        if (st.nodes >= st.limit) return 0;
        const okF = tryValue(r, c, FILLED);
        const okE = tryValue(r, c, EMPTY);
        if (!okF && !okE) return -1;
        if (!okF) {
          grid[r * width + c] = EMPTY;
          forcedRows.add(r);
          forcedCols.add(c);
          forcedCount++;
          unknown--;
        } else if (!okE) {
          grid[r * width + c] = FILLED;
          forcedRows.add(r);
          forcedCols.add(c);
          forcedCount++;
          unknown--;
        }
      }
    }
    if (forcedCount === 0) return 0;
    const res = propagate(grid, p, [...forcedRows], [...forcedCols]);
    if (res !== 0) return res;
    unknown = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknown++;
    // Stop when a round forces too little to be worth another round.
    if (forcedCount < Math.max(2, Math.ceil(unknownAtStart / 100))) return 0;
    if (st.nodes >= st.limit) return 0;
  }
  return 0;
}

// Depth-first search: propagate, then branch on a whole line's placements
// when one of the most constrained lines has few of them left, else on a
// single cell. Returns the solved grid, or null when this branch
// contradicts or the node budget runs out. `seedRows`/`seedCols` seed the
// worklist with the guessed lines (null at the root, where every line is
// seeded; an empty array seeds none).
function search(
  grid: Int8Array,
  p: Puzzle,
  st: SearchState,
  seedRows: number[] | null,
  seedCols: number[] | null,
): Int8Array | null {
  st.nodes++;
  const res = propagate(grid, p, seedRows, seedCols);
  if (res === -1) return null;
  if (res === 1) return grid;
  if (st.nodes >= st.limit) return null;
  const { width, height } = p;
  const rowLeft = new Int32Array(height);
  const colLeft = new Int32Array(width);
  for (let r = 0; r < height; r++) {
    for (let c = 0; c < width; c++) {
      if (grid[r * width + c] === UNKNOWN) {
        rowLeft[r]!++;
        colLeft[c]!++;
      }
    }
  }
  // Branch over a whole line's placements when one of the most constrained
  // lines has few of them left: fixing the entire line at once triggers a
  // far stronger cascade than guessing a single cell.
  const lineBuf = new Int8Array(Math.max(width, height));
  const cand: { isRow: boolean; index: number; unknown: number }[] = [];
  for (let r = 0; r < height; r++) {
    if (rowLeft[r]! > 0) cand.push({ isRow: true, index: r, unknown: rowLeft[r]! });
  }
  for (let c = 0; c < width; c++) {
    if (colLeft[c]! > 0) cand.push({ isRow: false, index: c, unknown: colLeft[c]! });
  }
  cand.sort((a, b) => a.unknown - b.unknown);
  let bestLine: { isRow: boolean; index: number; count: number } | null = null;
  for (const c of cand.slice(0, 8)) {
    const line = copyLine(grid, p, c.isRow, c.index, lineBuf);
    const clue = c.isRow ? p.rows[c.index]! : p.cols[c.index]!;
    const count = countPlacements(line, clue, PLACEMENT_CAP);
    if (count > 1 && (bestLine === null || count < bestLine.count)) {
      bestLine = { isRow: c.isRow, index: c.index, count };
      if (count === 2) break;
    }
  }
  if (bestLine !== null && bestLine.count <= PLACEMENT_CAP) {
    const line = copyLine(grid, p, bestLine.isRow, bestLine.index, lineBuf);
    const clue = bestLine.isRow
      ? p.rows[bestLine.index]!
      : p.cols[bestLine.index]!;
    const placements = enumeratePlacements(line, clue, PLACEMENT_CAP);
    if (placements !== null) {
      for (const pl of placements) {
        const next = grid.slice();
        if (bestLine.isRow) {
          for (let c = 0; c < width; c++) next[bestLine.index * width + c] = pl[c]!;
        } else {
          for (let r = 0; r < height; r++) {
            next[r * width + bestLine.index] = pl[r]!;
          }
        }
        // The branch sets the whole line at once, so the child must
        // re-solve every line the placement touches: the line itself and
        // ALL of its crossing lines. Seeding only the line would let the
        // child claim "solved" without ever checking the crossing lines.
        const allRows = Array.from({ length: height }, (_, r) => r);
        const allCols = Array.from({ length: width }, (_, c) => c);
        const solved = search(
          next,
          p,
          st,
          bestLine.isRow ? [bestLine.index] : allRows,
          bestLine.isRow ? allCols : [bestLine.index],
        );
        if (solved !== null) return solved;
        if (st.nodes >= st.limit) return null;
      }
      return null;
    }
  }
  // Fallback: branch on a single cell of the most constrained line, the
  // one whose consistent placements split most evenly between filling it
  // and leaving it empty (maximum entropy: either guess prunes about half
  // of that line's placements). Try the majority value first.
  const top = cand[0]!;
  const topLine = copyLine(grid, p, top.isRow, top.index, lineBuf);
  const topClue = top.isRow ? p.rows[top.index]! : p.cols[top.index]!;
  const { pref: cp, suff: cs, total } = lineCounts(topLine, topClue, 1e12);
  const nk = topClue.length;
  const w2 = nk + 1;
  let bestR = -1;
  let bestC = -1;
  let bestDiff = Infinity;
  let bestFirst: number = FILLED;
  for (let i = 0; i < topLine.length; i++) {
    if (topLine[i] !== UNKNOWN) continue;
    let emptyCnt = 0;
    for (let b = 0; b <= nk; b++) {
      emptyCnt += cp[i * w2 + b]! * cs[(i + 1) * w2 + b]!;
    }
    const fillCnt = total - emptyCnt;
    const diff = Math.abs(emptyCnt - fillCnt);
    if (diff < bestDiff) {
      bestDiff = diff;
      if (top.isRow) {
        bestR = top.index;
        bestC = i;
      } else {
        bestR = i;
        bestC = top.index;
      }
      bestFirst = fillCnt >= emptyCnt ? FILLED : EMPTY;
    }
  }
  const order =
    bestFirst === FILLED ? [FILLED, EMPTY] : [EMPTY, FILLED];
  for (const v of order) {
    const next = grid.slice();
    next[bestR * width + bestC] = v;
    const solved = search(next, p, st, [bestR], [bestC]);
    if (solved !== null) return solved;
    if (st.nodes >= st.limit) return null;
  }
  return null;
}

function gridText(grid: Int8Array, p: Puzzle): string {
  const lines: string[] = [];
  for (let r = 0; r < p.height; r++) {
    let row = '';
    for (let c = 0; c < p.width; c++) {
      row += grid[r * p.width + c] === FILLED ? '#' : '.';
    }
    lines.push(row);
  }
  return lines.join('\n') + '\n';
}

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const ids = readdirSync(INPUT).sort();
const puzzles = ids.map((id) => ({
  id,
  p: parsePuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8')),
}));
// Smallest first, so the big puzzles inherit whatever budget the small
// ones did not need.
puzzles.sort((a, b) => a.p.width * a.p.height - b.p.width * b.p.height);

function solvePuzzle(p: Puzzle): Int8Array {
  const grid = new Int8Array(p.width * p.height).fill(UNKNOWN);
  let status = propagate(grid, p, null, null);
  if (status === 1) return grid;
  if (status === -1) return grid;
  // Phase A: search first. Some puzzles (i006) fall to plain search in
  // under a hundred nodes, while probing them costs tens of seconds, so
  // probing must not run before search has had its chance. The 60-70
  // puzzles resist DFS (200k nodes did not crack one), so they get only a
  // token search budget — spending more there risks the 60s wall for the
  // whole set while buying no score.
  const phaseALimit = p.width * p.height > 2500 ? 100 : 2000;
  const stA: SearchState = { nodes: 0, limit: phaseALimit };
  const quick = search(grid, p, stA, null, null);
  if (quick !== null) return quick;
  // The 60-70 puzzles stall under probing (a round forces 0-1 cells) and
  // resist DFS, so spending the probing budget on them buys nothing.
  if (p.width * p.height > 2500) return grid;
  // Phase B: full probing to a fixpoint, then Phase C: search the rest.
  const stB: SearchState = { nodes: 0, limit: 30000 };
  status = probeFixpoint(grid, p, stB);
  if (status === 1) return grid;
  if (status === -1) return grid;
  const stC: SearchState = { nodes: 0, limit: budgetFor(p) };
  return search(grid, p, stC, null, null) ?? grid;
}

for (const { id, p } of puzzles) {
  const grid = solvePuzzle(p);
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'solution.txt'), gridText(grid, p));
}
