import { NextResponse } from "next/server";
import { getSessionUser } from "@/lib/auth";
import { summarizeJournalExits } from "@/lib/journal-exit-summary";
import { getMarketCandles } from "@/lib/market-data";
import { listBrandenExitAnalysisTrades } from "@/lib/store";

export const maxDuration = 60;

async function loadCandles(symbols: string[]) {
  const candles = new Map<string, Awaited<ReturnType<typeof getMarketCandles>>>();
  const failed = new Set<string>();

  for (let index = 0; index < symbols.length; index += 6) {
    const batch = symbols.slice(index, index + 6);
    const results = await Promise.all(
      batch.map(async (symbol) => ({ symbol, values: await getMarketCandles(symbol, "1d").catch(() => []) }))
    );

    results.forEach(({ symbol, values }) => {
      if (values.length) candles.set(symbol, values);
      else failed.add(symbol);
    });
  }

  return { candles, failed };
}

export async function GET(request: Request) {
  const user = await getSessionUser();
  if (!user) {
    return NextResponse.json({ error: "Unauthorized." }, { status: 401 });
  }

  try {
    const url = new URL(request.url);
    return NextResponse.json({
      user,
      ...await summarizeJournalExits(url, await listBrandenExitAnalysisTrades(), loadCandles)
    });
  } catch (error) {
    return NextResponse.json(
      { error: error instanceof Error ? error.message : "Could not calculate aggregate exit analysis." },
      { status: 500 }
    );
  }
}
