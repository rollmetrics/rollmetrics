import { beforeAll, describe, expect, it } from "vitest";

let STYLES_CSS = "";

beforeAll(async () => {
  const fsMod = (await import(/* @vite-ignore */ ["node", "fs"].join(":"))) as {
    readFileSync: (path: string, encoding: string) => string;
  };
  STYLES_CSS = fsMod.readFileSync("src/styles.css", "utf8");
});

function extractBlock(source: string, headerPattern: RegExp): string {
  const match = headerPattern.exec(source);
  expect(match, `Missing CSS block matching ${headerPattern}`).not.toBeNull();
  const start = match!.index + match![0].length;
  let depth = 1;
  let i = start;
  while (i < source.length && depth > 0) {
    if (source[i] === "{") depth += 1;
    else if (source[i] === "}") depth -= 1;
    i += 1;
  }
  return source.slice(start, i - 1);
}

describe("Mobile scroll-up lockup regression guards", () => {
  it("keeps html and body as a single unbounded document scroller (no height: 100% or overflow-x: hidden)", () => {
    const rootBlock = extractBlock(STYLES_CSS, /html,\s*\nbody\s*\{/);
    expect(rootBlock).not.toMatch(/(?:^|[;\s])height\s*:\s*100%/);
    expect(rootBlock).not.toMatch(/overflow-x\s*:\s*hidden/);
    expect(rootBlock).toMatch(/height\s*:\s*auto/);
    expect(rootBlock).toMatch(/min-height\s*:\s*100%/);
    expect(rootBlock).toMatch(/overflow-x\s*:\s*clip/);
    expect(rootBlock).toMatch(/overflow-y\s*:\s*visible/);
  });

  it("prevents .app-shell from becoming an accidental scroll container via overflow-x: hidden", () => {
    const appShellBlock = extractBlock(STYLES_CSS, /^\.app-shell\s*\{/m);
    expect(appShellBlock).not.toMatch(/overflow-x\s*:\s*hidden/);
    expect(appShellBlock).toMatch(/overflow-x\s*:\s*clip/);
  });

  it("disables nested vertical scroll containers on mobile (<= 959px) for .app-shell, .overview-home, .admin-dashboard, and .rail-list", () => {
    const mobileBlock = extractBlock(STYLES_CSS, /@media\s*\(max-width:\s*959px\)\s*\{/);
    expect(mobileBlock).toMatch(/\.app-shell\s*\{[\s\S]*?overflow-y\s*:\s*visible/);
    expect(mobileBlock).toMatch(/\.overview-home,\s*\n\s*\.admin-dashboard\s*\{[\s\S]*?overflow-y\s*:\s*visible/);
    expect(mobileBlock).toMatch(/\.rail-list\s*\{[\s\S]*?overflow-y\s*:\s*visible/);
  });
});
