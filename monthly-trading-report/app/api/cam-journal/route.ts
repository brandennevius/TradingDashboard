import { privateJsonResponse, privateJsonTag, privateNotModified } from "@/lib/private-json-response";
import { NextResponse } from "next/server";
import { getSessionUser } from "@/lib/auth";
import { CamJournalConflict, parseCamJournalPatch } from "@/lib/cam-journal-rows";
import { getCamDashboardState, getCamJournalReadVersion, getCamJournalState, patchCamJournalRows, saveCamJournalState } from "@/lib/store";

export async function GET(request: Request) {
  const user = await getSessionUser();

  if (!user) {
    return NextResponse.json({ error: "Unauthorized." }, { status: 401 });
  }

  try {
    const params = new URL(request.url).searchParams;
    const dashboard = params.get("view") === "dashboard";
    const dateParam = (name: string) => {
      const value = params.get(name) || "";
      return /^\d{4}-\d{2}-\d{2}$/.test(value) ? value : "";
    };
    const start = dashboard ? dateParam("start") : "";
    const end = dashboard ? dateParam("end") : "";
    const portfolios = dashboard ? params.getAll("portfolio").slice(0, 100) : [];
    const version = await getCamJournalReadVersion();
    const tag = version === null ? undefined : privateJsonTag(JSON.stringify(["cam-journal-v2", user, version, dashboard, start, end, portfolios]));
    const unchanged = tag && privateNotModified(request, tag);
    if (unchanged) return unchanged;
    const identity = { readOnly: user.id !== "cam" || Boolean(user.readOnly), user };
    const summary = dashboard ? await getCamDashboardState(start, end, portfolios) : null;
    if (summary) return privateJsonResponse(request, { ...summary, ...identity, dashboard: true }, tag);
    const { tradeStorage, rowVersion, ...state } = await getCamJournalState();
    return privateJsonResponse(request, { state, ...identity, rowVersion: tradeStorage === "rows-v1" ? rowVersion : undefined }, tag);
  } catch (error) {
    return NextResponse.json(
      { error: error instanceof Error ? error.message : "Could not load Cam journal." },
      { status: 500 }
    );
  }
}

export async function PUT(request: Request) {
  const user = await getSessionUser();

  if (!user) {
    return NextResponse.json({ error: "Unauthorized." }, { status: 401 });
  }

  if (user.id !== "cam" || user.readOnly) {
    return NextResponse.json({ error: "Cam journal is read-only for this user." }, { status: 403 });
  }

  const body = await request.json();
  const state = body && typeof body.state === "object" ? body.state : {};
  const serializedState = JSON.stringify(state);

  if (serializedState.includes("data:image/")) {
    return NextResponse.json(
      { error: "Embedded screenshots are not allowed. Upload screenshots separately before saving the journal." },
      { status: 413 }
    );
  }

  try {
    const saved = await saveCamJournalState(state);
    return NextResponse.json({ state: saved, readOnly: false, user });
  } catch (error) {
    return NextResponse.json(
      { error: error instanceof Error ? error.message : "Could not save Cam journal." },
      { status: error instanceof CamJournalConflict ? 409 : 500 }
    );
  }
}


export async function PATCH(request: Request) {
  const user = await getSessionUser();
  if (!user) return NextResponse.json({ error: "Unauthorized." }, { status: 401 });
  if (user.id !== "cam" || user.readOnly) return NextResponse.json({ error: "Cam journal is read-only for this user." }, { status: 403 });

  const body = await request.json().catch(() => null);
  const patch = parseCamJournalPatch(body);
  if (!patch) return NextResponse.json({ error: "Invalid journal changes." }, { status: 400 });
  if (JSON.stringify(patch).includes("data:image/")) {
    return NextResponse.json({ error: "Upload screenshots separately before saving the journal." }, { status: 413 });
  }

  try {
    return NextResponse.json({ rowVersion: await patchCamJournalRows(patch) });
  } catch (error) {
    return NextResponse.json(
      { error: error instanceof Error ? error.message : "Could not save Cam journal changes." },
      { status: error instanceof CamJournalConflict ? 409 : 500 }
    );
  }
}
