import { notFound, redirect } from "next/navigation";
import { getSessionUser } from "@/lib/auth";
import Demo from "../Demo";

export default async function Page({params,searchParams}:{
  params:Promise<{view:string}>;
  searchParams:Promise<{tradeId?:string}>;
}) {
  if (!(await getSessionUser())) redirect("/");
  const {view} = await params;
  if (!["dashboard","trade-log","calendar","strategy-analyzer","setup-builder"].includes(view)) notFound();
  return <Demo view={view} tradeId={(await searchParams).tradeId} />;
}
