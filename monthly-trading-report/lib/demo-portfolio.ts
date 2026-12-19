"use client";
import {createContext,useContext} from "react";

export const DemoContext = createContext(false);
export function useDemoPortfolio() { return useContext(DemoContext); }

// This route has its own simulated rows. Never fall back to account data.
export async function demoRead() {
  if(process.env.NEXT_PUBLIC_JOURNAL_DEMO==="1")return fetch("/api/journal/branden/trade-log",{cache:"no-store"});
  const {default: data} = await import("../app/demo/sample.json");
  return Response.json(data);
}
