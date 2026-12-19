import { applyDemoHistory, demoHistoryCookie, demoHistoryData, previewDemoHistory, readDemoHistory } from "@/lib/demo-history";
import { historyError } from "@/lib/snaptrade-history";
import { NextResponse, type NextRequest } from "next/server";
import { beginDemoOAuth, completeDemoOAuth, demoOAuthConfig, demoOAuthCookie, demoOAuthLifetime, demoOAuthOrigin, demoOAuthPage } from "@/lib/demo-snaptrade-oauth";
import { applyDemoTradeEdits, demoTradeEditsCookie, readDemoTradeEdits, saveDemoTradeEdits } from "@/lib/demo-trade-edits";
import { getMarketCandlesWithProvider, getYahooMarketCandles, marketTimeframe } from "@/lib/market-data";
import { calculateGauge, loadGaugeCandles } from "@/lib/market-gauge";
import { loadSandbox, saveSandbox, sandboxExposure, sandboxJournal } from "@/lib/demo-sandbox";

import { demoPortfoliosCookie, mapSandboxPortfolios, readDemoPortfolios, updateDemoPortfolios } from "@/lib/demo-portfolios";

export const maxDuration = 90;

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
  let response = oauthRedirect(new URL(demoOAuthPage + "?oauth=unavailable", request.nextUrl.origin));
  if (config) {
    try {
      const result = await completeDemoOAuth(config, request.nextUrl.searchParams, request.cookies.get(demoOAuthCookie)?.value || "");
      response = oauthRedirect(result.portal ?? new URL(demoOAuthPage + "?oauth=" + result.status, request.nextUrl.origin));
      if (result.dataset) {
        saveSandbox(response,result.dataset,config.clientSecret);
        response.cookies.set(demoHistoryCookie,"",{...oauthCookieOptions,maxAge:0});
        response.cookies.set(demoTradeEditsCookie,"",{...oauthCookieOptions,maxAge:0});
      }
    } catch {
      response = oauthRedirect(new URL(demoOAuthPage + "?oauth=account-error", request.nextUrl.origin));
    }
  }
  response.cookies.set(demoOAuthCookie, "", { ...oauthCookieOptions, maxAge: 0 });
  return response;
}

export async function GET(request: NextRequest, context: Context) {
  if (process.env.JOURNAL_PUBLIC_DEMO !== "1") return respond({ error: "Not found." }, 404);
  const path = (await context.params).path.join("/");
  const rawDataset = loadSandbox(request);
  const portfolioState = readDemoPortfolios(request.cookies.get(demoPortfoliosCookie)?.value,rawDataset);
  const dataset = mapSandboxPortfolios(rawDataset,portfolioState);
  const edits = readDemoTradeEdits(request.cookies.get(demoTradeEditsCookie)?.value);
  const journal = () => {
    const data = demoHistoryData(dataset,readDemoHistory(request.cookies.get(demoHistoryCookie)?.value,dataset));
    return { ...data, portfolios: [...new Set([...portfolioState.portfolios,...data.portfolios])], defaultPortfolio:portfolioState.defaultPortfolio, trades: data.trades.map(trade => applyDemoTradeEdits(trade, edits)) };
  };
  switch (path) {
    case "demo/snaptrade/status": return respond({
      available: Boolean(demoOAuthConfig(request.nextUrl.origin)),
      publicUrl: demoOAuthOrigin + demoOAuthPage,
      capturedAt:dataset.capturedAt,
      portfolios:portfolioState.portfolios, defaultPortfolio:portfolioState.defaultPortfolio,
      accounts:rawDataset.accounts.map(a=>({key:a.key,name:a.name,portfolio:portfolioState.links.find(link=>link.key===a.key)?.portfolio,coverage:a.coverage,transactions:a.transactions.length,activity:a.transactions,positions:a.positions.results,orders:a.orders,balances:a.balances}))
    });
    case "demo/snaptrade/callback": return oauthCallback(request);
    case "demo/sandbox/export": return respond(rawDataset);
    case "snaptrade/exposure": return respond(sandboxExposure(dataset,journal().trades));
    case "session": return respond({ user: sandboxJournal(dataset).user });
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
      const data=await loadGaugeCandles();
      const result=calculateGauge(data,request.nextUrl.searchParams.get("session_date") || data.SPY?.at(-1)?.time || "");
      return result ? respond(result) : respond({error:"Market data unavailable."},422);
    }
    case "settings/market-cycle": return respond({ entries: [] });
    case "watchlists": return respond({ watchlists: [] });
    case "journal/branden/exit-analysis": return respond({error:"Exit analysis requires comparable execution and market prices."},422);
    case "journal/branden/market-context": return request.nextUrl.searchParams.has("tradeId") ? respond({error:"Market context unavailable for Sandbox executions."},422) : respond({contexts:{}});
    case "journal/branden/mtd-snapshot": return respond({ emailConfigured: false });
    default: {
      const excursion = /^trades\/([^/]+)\/excursion$/.exec(path);
      if (excursion) {
        const trade = journal().trades.find(trade => trade.id === excursion[1]);
        return trade ? respond({error:"Comparable historical market prices are unavailable for Sandbox executions."},422) : respond({ error: "Trade not found." }, 404);
      }
      if (path.startsWith("market-data/")) {
        const symbol=path.slice("market-data/".length).toUpperCase();
        const timeframe=marketTimeframe(request.nextUrl.searchParams.get("timeframe"));
        const crypto=dataset.accounts.some(account=>account.positions.results.some(p=>p.instrument.symbol.toUpperCase()===symbol && p.instrument.kind==="crypto") ||
          account.transactions.some(t=>t.instrument?.symbol?.toUpperCase()===symbol && t.instrument.kind==="crypto"));
        if(crypto) {
          const candles=await getYahooMarketCandles(symbol+"-USD",timeframe).catch(()=>[]);
          return respond({symbol,timeframe,provider:candles.length?"yahoo":"unavailable",candles:candles.slice(-520)});
        }
        return respond(await getMarketCandlesWithProvider(symbol,timeframe));
      }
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
  if (path === "demo/portfolios") {
    const dataset=loadSandbox(request);
    const state=readDemoPortfolios(request.cookies.get(demoPortfoliosCookie)?.value,dataset);
    try {
      const result=updateDemoPortfolios(state,await request.json());
      const response=respond(result.state);
      response.cookies.set(demoPortfoliosCookie,result.value,{...oauthCookieOptions,secure:request.nextUrl.protocol==="https:",maxAge:60*60*24*30});
      return response;
    } catch(error) {return respond({error:error instanceof Error?error.message:"Could not save portfolio."},400);}
  }
  if (path === "snaptrade/history") {
    const form=await request.formData().catch(()=>null);
    if(!form)return respond({error:"Invalid request."},400);
    const dataset=loadSandbox(request);
    const state=readDemoHistory(request.cookies.get(demoHistoryCookie)?.value,dataset);
    const options={path:"/",httpOnly:true,sameSite:"lax",secure:request.nextUrl.protocol==="https:"} as const;
    try {
      if(form.get("action")==="coverage"){const account=dataset.accounts.find(a=>a.key===form.get("preview"));return account?respond(account.coverage):respond({error:"Account unavailable"},404);}
      const ticket=form.get("ticket");
      if(ticket){
        if(form.get("confirm")!=="yes")return respond({error:"Confirm the preview."},400);
        const saved=applyDemoHistory(state,String(ticket),dataset);
        const response=NextResponse.redirect(new URL("/journal/branden/trade-log?"+new URLSearchParams({portfolio:saved.portfolio,start:saved.start,end:saved.end}),request.nextUrl.origin),303);
        response.cookies.set(demoHistoryCookie,saved.value,options);
        return response;
      }
      const preview=previewDemoHistory(state,{account:form.get("preview"),start:form.get("start"),end:form.get("end"),name:form.get("name")},dataset);
      const response=new NextResponse(preview.response.body,{status:preview.response.status,headers:preview.response.headers});
      response.cookies.set(demoHistoryCookie,preview.value,options);
      return response;
    } catch(error){return historyError(error);}
  }
  if (path !== "demo/replay") return respond({ error: "The public journal is read-only." }, 403);
  const body=await request.json().catch(()=>null);
  if(body?.action!=="reset")return respond({error:"Only reset is supported."},400);
  const response=respond({ok:true});
  response.cookies.set(demoHistoryCookie,"",{...oauthCookieOptions,maxAge:0});
  response.cookies.set(demoTradeEditsCookie,"",{...oauthCookieOptions,maxAge:0});
  response.cookies.set(demoPortfoliosCookie,"",{...oauthCookieOptions,maxAge:0});
  return response;
}

export async function PUT(request: NextRequest, context: Context) {
  if (process.env.JOURNAL_PUBLIC_DEMO !== "1") return respond({ error: "Not found." }, 404);
  if (request.headers.get("origin") !== request.nextUrl.origin) return respond({ error: "Invalid origin." }, 403);
  const path = (await context.params).path;
  if (path.length !== 2 || path[0] !== "trades") return respond({ error: "Not found." }, 404);
  const rawDataset = loadSandbox(request);
  const dataset=mapSandboxPortfolios(rawDataset,readDemoPortfolios(request.cookies.get(demoPortfoliosCookie)?.value,rawDataset));
  const trade = demoHistoryData(dataset,readDemoHistory(request.cookies.get(demoHistoryCookie)?.value,dataset)).trades.find(candidate => candidate.id === path[1]);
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
