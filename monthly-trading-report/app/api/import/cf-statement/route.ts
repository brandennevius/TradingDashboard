import { parseIbkrFlex, IbkrImportError } from "@/lib/ibkr-flex";
import { importIbkrFlexStatement, getBrandenPortfolioSettings } from "@/lib/store";
import { after, NextResponse } from "next/server";
import { refreshMarketArchive } from "@/lib/market-context-service";
import crypto from "node:crypto";
import { getSessionUser } from "@/lib/auth";
import { buildCfTradesFromExecutionHistory, parseCfStatementText } from "@/lib/cf-statement";
import { cfImportTradesEquivalent, mergeCfExecutionHistory, replaceActiveWorkingOrders } from "@/lib/cf-import-idempotency";
import { applyManualFieldsToCfStatementTrade } from "@/lib/cf-import-reconciliation";
import { MERGED_TRADE_SOURCE } from "@/lib/trade-merge";
import {
  listCfStatementTrades,
  listTrades,
  replaceCfStatementImport,
} from "@/lib/store";
import type { TradeExecution, TradeLogEntry, TradeLogInput } from "@/lib/types";

function executionHistoryFromTrade(trade: TradeLogEntry | TradeLogInput): TradeExecution[] {
  return (trade.executions || []).map((execution) => ({
    ...execution,
    source: trade.symbol
  }));
}

export async function POST(request: Request) {
  const user = await getSessionUser();

  if (!user) {
    return NextResponse.json({ error: "Unauthorized." }, { status: 401 });
  }

  if (user.readOnly) {
    return NextResponse.json({ error: "This account is read-only." }, { status: 403 });
  }

  const formData = await request.formData();
  const file = formData.get("file");
  const portfolioTag = String(formData.get("portfolioTag") || "").trim();

  if (!portfolioTag) {
    return NextResponse.json({ error: "A portfolio is required for broker statement import." }, { status: 400 });
  }

  if (!(file instanceof File)) {
    return NextResponse.json({ error: "A PDF statement or IBKR Flex XML file is required." }, { status: 400 });
  }

  if (file.size > 10 * 1024 * 1024) return NextResponse.json({ error: "Statement files must be under 10 MB." }, { status: 400 });
  if (/\.xml$/i.test(file.name) || /xml/i.test(file.type)) {
    try {
      if (user.id !== "branden") return NextResponse.json({ error: "IBKR import is available in Branden's personal journal." }, { status: 403 });
      const xml = await file.text();
      const parsed = parseIbkrFlex(xml);
      const hash = crypto.createHash("sha256").update(xml).digest("hex");
      return NextResponse.json(await importIbkrFlexStatement(user.id, portfolioTag, parsed, hash, file.name));
    } catch (error) {
      return NextResponse.json({ error: error instanceof Error ? error.message : "IBKR import failed." }, { status: error instanceof IbkrImportError ? 400 : 500 });
    }
  }
  if (!/\.pdf$/i.test(file.name)) return NextResponse.json({ error: "Choose a CF PDF or IBKR Flex XML file." }, { status: 400 });
  // A CF upload must never overwrite an IBKR portfolio's accounting snapshot.
  const portfolioTrades = (await listTrades()).filter(t => t.userId === user.id && t.portfolioTag === portfolioTag);
  if ((await getBrandenPortfolioSettings()).portfolioMeta?.[portfolioTag]?.equitySource === "IBKR Flex" || portfolioTrades.some(t => t.importSource === "ibkr-flex-xml")) return NextResponse.json({ error: "Choose a separate portfolio for CF statements." }, { status: 400 });
  try {
    const PDFParser = (await import("pdf2json")).default;
    const buffer = Buffer.from(await file.arrayBuffer());
    const sourceHash = crypto.createHash("sha256").update(buffer).digest("hex");
    const parser = new PDFParser(undefined, true);

    const sourceText = await new Promise<string>((resolve, reject) => {
      parser.on("pdfParser_dataError", (error: Error | { parserError: Error }) =>
        reject(error instanceof Error ? error : error?.parserError || new Error("CF PDF parse failed."))
      );
      parser.on("pdfParser_dataReady", () => resolve(parser.getRawTextContent() || ""));
      parser.parseBuffer(buffer);
    });

    if (!sourceText.trim()) {
      return NextResponse.json({ error: "No importable text was extracted from that CF statement." }, { status: 400 });
    }

    const parsedStatement = parseCfStatementText(sourceText, user.id, portfolioTag);
    const statementTrades = parsedStatement.trades;

    if (!statementTrades.length) {
      return NextResponse.json({ error: "No importable CF trades were found in that statement." }, { status: 400 });
    }

    if (!parsedStatement.equityStatementDate) {
      return NextResponse.json(
        { error: "The statement coverage date could not be determined, so a dated broker snapshot was not stored." },
        { status: 400 }
      );
    }

    const [existingCfTrades, allExistingTrades] = await Promise.all([
      listCfStatementTrades(user.id, portfolioTag),
      listTrades()
    ]);
    const existingPortfolioTrades = allExistingTrades.filter(
      (trade) => trade.userId === user.id && trade.portfolioTag === portfolioTag
    );
    const existingKeys = new Set(existingCfTrades.map((trade) => trade.importRowKey));
    const existingExecutionHistory = existingCfTrades.flatMap(executionHistoryFromTrade);
    const statementExecutionHistory = statementTrades.flatMap(executionHistoryFromTrade);
    const executionHistory = mergeCfExecutionHistory(existingExecutionHistory, statementExecutionHistory, {
      statementStartDate: parsedStatement.equityStatementStartDate,
      statementEndDate: parsedStatement.equityStatementDate,
      currentStatementSymbols: [
        ...parsedStatement.transactions.map((transaction) => transaction.symbol),
        ...parsedStatement.openPositions.map((position) => position.symbol)
      ],
      currentOpenSymbols: parsedStatement.openPositions.map((position) => position.symbol),
      mergedTradeExecutions: existingPortfolioTrades
        .filter((trade) => trade.importSource === MERGED_TRADE_SOURCE)
        .flatMap(executionHistoryFromTrade)
    });
    const rebuiltTrades = buildCfTradesFromExecutionHistory(
      executionHistory,
      parsedStatement.openPositions,
      parsedStatement.workingOrders,
      user.id,
      portfolioTag
    ).map((trade) => applyManualFieldsToCfStatementTrade(trade, existingPortfolioTrades));

    const tradesChanged = !cfImportTradesEquivalent(existingCfTrades, rebuiltTrades);
    const activeWorkingOrders = replaceActiveWorkingOrders(parsedStatement.workingOrders);
    const saved = await replaceCfStatementImport(user.id, portfolioTag, rebuiltTrades, {
      currentEquity: parsedStatement.currentEquity,
      statementEquity: parsedStatement.statementEquity,
      floatingPnl: parsedStatement.floatingPnl,
      equitySource: "CF Import",
      equityStatementDate: parsedStatement.equityStatementDate,
      workingOrders: activeWorkingOrders
    }, {
      userId: user.id,
      portfolioTag,
      coverageDate: parsedStatement.equityStatementDate,
      sourceHash,
      sourceFilename: file.name,
      balance: parsedStatement.balance,
      currentEquity: parsedStatement.statementEquity,
      statementEquity: parsedStatement.statementEquity,
      floatingPnl: parsedStatement.floatingPnl,
      openPositions: parsedStatement.openPositions,
      workingOrders: activeWorkingOrders
    }, tradesChanged);
    const created = rebuiltTrades.filter((trade) => !existingKeys.has(trade.importRowKey)).length;
    const updated = tradesChanged ? rebuiltTrades.length - created : 0;
    const openTrades = rebuiltTrades.filter((trade) => trade.status === "OPEN").length;
    const closedTrades = rebuiltTrades.length - openTrades;
    const needsReview = rebuiltTrades.filter((trade) => trade.customTags.includes("Needs review")).length;

    if (user.id === "branden") after(async () => {
      try { await refreshMarketArchive(); }
      catch (error) { console.error("Post-import market history refresh failed", error instanceof Error ? error.message : "unknown"); }
    });

    return NextResponse.json({
      imported: rebuiltTrades.length,
      created,
      updated,
      openTrades,
      closedTrades,
      needsReview,
      replaced: saved.count,
      tradesChanged: saved.tradesReplaced,
      currentEquity: parsedStatement.currentEquity,
      statementEquity: parsedStatement.statementEquity,
      floatingPnl: parsedStatement.floatingPnl,
      equityStatementDate: parsedStatement.equityStatementDate
    });
  } catch (error) {
    return NextResponse.json(
      {
        error:
          error instanceof Error
            ? `CF import failed on the server: ${error.message}`
            : "CF import failed on the server."
      },
      { status: 500 }
    );
  }
}
