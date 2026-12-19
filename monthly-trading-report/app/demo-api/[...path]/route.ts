import { applyDemoHistory, demoHistoryCookie, demoHistoryData, previewDemoHistory, readDemoHistory } from "@/lib/demo-history";
import { historyError } from "@/lib/snaptrade-history";
import { NextResponse, type NextRequest } from "next/server";
import { beginDemoOAuth, completeDemoOAuth, demoOAuthConfig, demoOAuthCookie, demoOAuthLifetime, demoOAuthOrigin, demoOAuthPage } from "@/lib/demo-snaptrade-oauth";
import { applyDemoTradeEdits, demoTradeEditsCookie, readDemoTradeEdits, saveDemoTradeEdits } from "@/lib/demo-trade-edits";
import { marketTimeframe } from "@/lib/market-data";
import { summarizeMarketContext } from "@/lib/trade-market-context";
import { summarizeJournalExits } from "@/lib/journal-exit-summary";
import { demoCandles, demoCookie, demoData, demoExcursion, demoGauge, demoHistoryFirst, demoHistoryLast, demoMarketContext, demoReplay, demoStage, stages } from "@/lib/public-journal-demo";

type Context = { params: Promise<{ path: string[] }> };
const respond = (data: unknown, status = 200) =>
  NextResponse.json(data, { status, headers: { "Cache-Control": "private, no-store" } });

function oauthRedirect(url: URL) {
  const response = NextResponse.redirect(url, 303);
  response.headers.set("Cache-Control", "no-store");
  response.headers.set("Referrer-Policy", "no-referrer");
  return response;
}

const oauthCookieOptions = { httpOnly: true, secure: true, sameSite: "lax", path: "/" } as const;

async function oauthCallback(request: NextRequest) {
  const config = demoOAuthConfig(request.nextUrl.origin);
  let status = "unavailable";
  if (config) {
    try {
      status = await completeDemoOAuth(config, request.nextUrl.searchParams, request.cookies.get(demoOAuthCookie)?.value || "");
    } catch {
      status = "account-error";
    }
  }
  const response = oauthRedirect(new URL(demoOAuthPage + "?oauth=" + status, request.nextUrl.origin));
  response.cookies.set(demoOAuthCookie, "", { ...oauthCookieOptions, maxAge: 0 });
  return response;
}

export async function GET(request: NextRequest, context: Context) {
  if (process.env.JOURNAL_PUBLIC_DEMO !== "1") return respond({ error: "Not found." }, 404);
  const path = (await context.params).path.join("/");
  const stage = demoStage(request.cookies.get(demoCookie)?.value);
  const edits = readDemoTradeEdits(request.cookies.get(demoTradeEditsCookie)?.value);
  const journal = () => {
    const data = demoHistoryData(stage,readDemoHistory(request.cookies.get(demoHistoryCookie)?.value));
    return { ...data, trades: data.trades.map(trade => applyDemoTradeEdits(trade, edits)) };
  };
  switch (path) {
    case "demo/snaptrade/status": return respond({
      available: Boolean(demoOAuthConfig(request.nextUrl.origin)),
      publicUrl: demoOAuthOrigin + demoOAuthPage
    });
    case "demo/snaptrade/callback": return oauthCallback(request);
    case "snaptrade/exposure": {
      const data = demoData(stage);
      const now = new Date().toISOString();
      const journalTrades = journal().trades;
      return respond(data.portfolios.map((portfolio,index) => {
        const trades = data.trades.filter(t => t.portfolioTag === portfolio && !t.hidden && t.groupRole !== "child");
        const brokerPnl = trades.reduce((sum,t) => sum + Number(t.pnl || 0),0);
        const pnl = journalTrades.filter(t => t.portfolioTag === portfolio && !t.hidden && t.groupRole !== "child")
          .reduce((sum,t) => sum + Number(t.pnl || 0),0);
        const invested = trades.filter(t => t.status === "OPEN").reduce((sum,t) => sum + Math.abs(t.shares * t.avgEntry),0);
        const equity = (index ? 75000 : 100000) + brokerPnl;
        const cash = equity - invested;
        return { portfolio, pnl, authorization:"Simulated · read-only", lastSync:now, failure:null, review:null,
          snapshot:{ equity, cash, invested, buyingPower:Math.max(0,cash)*(index ? 1 : 2), asOf:now, positionsAsOf:now, differences:[] } };
      }));
    }
    case "demo/replay": return respond(demoReplay(stage));
    case "session": return respond({ user: demoData(stage).user });
    case "reports": return respond({ reports: [] });
    case "trades":
    case "settings/branden-portfolios":
    case "settings/setup-checklists":
    case "journal/branden/trade-log":
    case "journal/branden/daily-review":
    case "journal/branden/calendar":
    case "journal/branden/benchmark":
    case "journal/branden/equity-history":
      return respond(journal());
    case "public/branden-open-positions": {
      const data = journal();
      return respond({ ...data, trades: data.trades.filter(trade => trade.status === "OPEN") });
    }
    case "settings/branden-columns": return respond({});
    case "market-gauge": {
      const result = demoGauge(request.nextUrl.searchParams.get("session_date") || undefined);
      return result ? respond(result) : respond({ error: "Sample market data is unavailable for this session." }, 422);
    }
    case "settings/market-cycle": return respond({ entries: [] });
    case "watchlists": return respond({ watchlists: [] });
    case "journal/branden/exit-analysis": {
      const data = journal();
      const summary = await summarizeJournalExits(request.nextUrl, data.trades.filter(trade => trade.exitDate),
        async symbols => ({ candles: new Map(symbols.map(symbol => [symbol, demoCandles(symbol, stage)])), failed: new Set() }));
      return respond({ user: data.user, ...summary });
    }
    case "journal/branden/market-context": {
      const id = request.nextUrl.searchParams.get("tradeId");
      if (!id) return respond({
        contexts: Object.fromEntries(journal().trades.map(trade => [trade.id, summarizeMarketContext(demoMarketContext(trade))]))
      });
      const trade = journal().trades.find(trade => trade.id === id);
      return trade ? respond({ context: demoMarketContext(trade), warning: "Market history uses sample data." })
        : respond({ error: "Trade not found." }, 404);
    }
    case "journal/branden/mtd-snapshot": return respond({ emailConfigured: false });
    default: {
      const excursion = /^trades\/([^/]+)\/excursion$/.exec(path);
      if (excursion) {
        const trade = journal().trades.find(trade => trade.id === excursion[1]);
        return trade ? respond({ excursion: demoExcursion(trade, stage) }) : respond({ error: "Trade not found." }, 404);
      }
      if (path.startsWith("market-data/")) return respond({
        candles: demoCandles(path.slice("market-data/".length), stage, marketTimeframe(request.nextUrl.searchParams.get("timeframe"))),
        simulated: true
      });
      return respond({ error: "This service is unavailable in the simulated journal." }, 404);
    }
  }
}

export async function POST(request: NextRequest, context: Context) {
  if (process.env.JOURNAL_PUBLIC_DEMO !== "1") return respond({ error: "Not found." }, 404);
  const path = (await context.params).path.join("/");
  if (request.headers.get("origin") !== request.nextUrl.origin) return respond({ error: "Invalid origin." }, 403);
  if (path === "demo/snaptrade/start") {
    const config = demoOAuthConfig(request.nextUrl.origin);
    if (!config) return oauthRedirect(new URL(demoOAuthPage + "?oauth=unavailable", request.nextUrl.origin));
    const { url, cookie } = beginDemoOAuth(config);
    const response = oauthRedirect(url);
    response.cookies.set(demoOAuthCookie, cookie, { ...oauthCookieOptions, maxAge: demoOAuthLifetime });
    return response;
  }
  if (path === "snaptrade/history") {
    const form=await request.formData().catch(()=>null);
    if(!form)return respond({error:"Invalid request."},400);
    const state=readDemoHistory(request.cookies.get(demoHistoryCookie)?.value);
    const options={path:"/",httpOnly:true,sameSite:"lax",secure:request.nextUrl.protocol==="https:"} as const;
    try {
      if(form.get("action")==="coverage")return respond({first:demoHistoryFirst,last:demoHistoryLast,initialComplete:true});
      const ticket=form.get("ticket");
      if(ticket){
        if(form.get("confirm")!=="yes")return respond({error:"Confirm the preview."},400);
        const saved=applyDemoHistory(state,String(ticket));
        const response=NextResponse.redirect(new URL("/journal/branden/trade-log?"+new URLSearchParams({portfolio:saved.portfolio,start:saved.start,end:saved.end}),request.nextUrl.origin),303);
        response.cookies.set(demoHistoryCookie,saved.value,options);
        return response;
      }
      const preview=previewDemoHistory(state,{account:form.get("preview"),start:form.get("start"),end:form.get("end"),name:form.get("name")},demoStage(request.cookies.get(demoCookie)?.value));
      const response=new NextResponse(preview.response.body,{status:preview.response.status,headers:preview.response.headers});
      response.cookies.set(demoHistoryCookie,preview.value,options);
      return response;
    } catch(error){return historyError(error);}
  }
  if (path !== "demo/replay") return respond({ error: "The public journal is read-only." }, 403);
  const body = await request.json().catch(() => null);
  const current = demoStage(request.cookies.get(demoCookie)?.value);
  if (body?.action !== "reset" && (body?.action !== "apply" || body?.stage !== current)) {
    return respond({ error: "Refresh the preview before applying a fill." }, 409);
  }
  const stage = body.action === "reset" ? "open" : stages[Math.min(stages.indexOf(current) + 1, stages.length - 1)];
  const response = respond(demoReplay(stage));
  const cookieOptions = { path: "/", httpOnly: true, sameSite: "lax", secure: request.nextUrl.protocol === "https:" } as const;
  response.cookies.set(demoCookie, stage, cookieOptions);
  if (body.action === "reset") {
    response.cookies.set(demoTradeEditsCookie, "", { ...cookieOptions, maxAge: 0 });
    response.cookies.set(demoHistoryCookie, "", { ...cookieOptions, maxAge: 0 });
  }
  return response;
}

export async function PUT(request: NextRequest, context: Context) {
  if (process.env.JOURNAL_PUBLIC_DEMO !== "1") return respond({ error: "Not found." }, 404);
  if (request.headers.get("origin") !== request.nextUrl.origin) return respond({ error: "Invalid origin." }, 403);
  const path = (await context.params).path;
  if (path.length !== 2 || path[0] !== "trades") return respond({ error: "Not found." }, 404);
  const stage = demoStage(request.cookies.get(demoCookie)?.value);
  const trade = demoHistoryData(stage,readDemoHistory(request.cookies.get(demoHistoryCookie)?.value)).trades.find(candidate => candidate.id === path[1]);
  if (!trade) return respond({ error: "Sample trade not found." }, 404);
  const body = await request.json().catch(() => null);
  if (!body || typeof body !== "object" || Array.isArray(body)) return respond({ error: "Invalid trade edit." }, 400);
  const edits = readDemoTradeEdits(request.cookies.get(demoTradeEditsCookie)?.value);
  const saved = saveDemoTradeEdits(trade, edits, body);
  if (!saved) return respond({ error: "This demo session has too many saved edits. Shorten the notes or restore a sample trade." }, 413);
  const response = respond({ trade: saved.trade });
  response.cookies.set(demoTradeEditsCookie, saved.value, {
    path: "/", httpOnly: true, sameSite: "lax", secure: request.nextUrl.protocol === "https:"
  });
  return response;
}
