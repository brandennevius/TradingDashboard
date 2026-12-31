import { randomUUID } from "node:crypto";
import { NextResponse } from "next/server";
import { getSessionUser } from "@/lib/auth";
import { isGoalTrader, isMilestonePercent, isProgressStatus, type GoalEntry, type Progress } from "@/lib/goals";
import { getPool } from "@/lib/store";

export const runtime = "nodejs";

const columns = 'id, kind, parent_id as "parentId", author, created_at as "createdAt", revision, data';
function failure(error: string, status: number) {
  return NextResponse.json({ error }, { status });
}

function record(value: unknown): Record<string, unknown> {
  return typeof value === "object" && value !== null ? value as Record<string, unknown> : {};
}

function field(value: unknown, label: string, max: number, required = true) {
  const text = typeof value === "string" ? value.trim() : "";
  if ((required && !text) || text.length > max) {
    throw new Error(`${label} ${required ? "is required and " : ""}must be at most ${max} characters.`);
  }
  return text;
}

function dateField(value: unknown) {
  const date = field(value, "Date", 10);
  const parsed = new Date(date);
  if (!/^\d{4}-\d{2}-\d{2}$/.test(date) || !Number.isFinite(parsed.valueOf()) || parsed.toISOString().slice(0, 10) !== date) {
    throw new Error("Enter a valid date.");
  }
  return date;
}

function parseMilestoneProgress(value: unknown): Progress["milestoneProgress"] {
  if (value === undefined) return undefined;
  const { target, percent } = record(value);
  if (!isMilestonePercent(percent)) throw new Error("Enter a whole-number milestone percentage from 0 to 100.");
  return { target: field(target, "Quarterly milestone", 2000), percent };
}

function parseData(kind: unknown, value: unknown): GoalEntry["data"] {
  const fields = record(value);
  switch (kind) {
    case "idea": {
      const owner = fields.owner;
      if (owner !== undefined && !isGoalTrader(owner)) throw new Error("Choose a trader for this idea.");
      return { title: field(fields.title, "Idea", 160), notes: field(fields.notes, "Notes", 8000, false), owner };
    }
    case "goal": {
      if (!isGoalTrader(fields.owner)) throw new Error("Assign the goal to a trader.");
      const completed = fields.completed;
      if (completed !== undefined && typeof completed !== "boolean") throw new Error("Choose a valid goal completion status.");
      if (!Array.isArray(fields.milestones) || fields.milestones.length !== 4) throw new Error("Include four quarterly milestone fields.");
      return {
        title: field(fields.title, "Goal name", 160),
        description: field(fields.description, "Description", 8000),
        measure: field(fields.measure, "Success criteria", 2000),
        habits: field(fields.habits, "Habits and actions", 2000, false),
        completed,
        owner: fields.owner,
        due: dateField(fields.due),
        milestones: Array.from(fields.milestones, (value) => field(value, "Milestone", 2000, false))
      };
    }
    case "progress": {
      const status = fields.status;
      if (status !== undefined && !isProgressStatus(status)) throw new Error("Choose a progress status.");
      return {
        date: dateField(fields.date),
        status,
        milestoneProgress: parseMilestoneProgress(fields.milestoneProgress),
        result: field(fields.result, "Result", 2000, status === undefined),
        notes: field(fields.notes, "Notes", 8000, false),
        nextStep: field(fields.nextStep, "Next step", 2000, false)
      };
    }
    case "review":
      if (typeof fields.score !== "number" || !Number.isInteger(fields.score) || fields.score < 0 || fields.score > 4) {
        throw new Error("Choose a score between 0 and 4.");
      }
      if (typeof fields.quarter !== "string" || !/^\d{4}-Q[1-4]$/.test(fields.quarter)) {
        throw new Error("Choose a valid quarter.");
      }
      return {
        quarter: fields.quarter,
        score: fields.score,
        milestone: field(fields.milestone, "Reviewed milestone", 2000, false) || undefined,
        evidence: field(fields.evidence, "Review evidence", 8000),
        nextFocus: field(fields.nextFocus, "Next-quarter focus", 2000)
      };
    default:
      throw new Error("Unknown entry type.");
  }
}

const uuid = /^[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}$/i;

export async function GET() {
  const user = await getSessionUser();
  if (!user) return failure("Sign in to view Goals.", 401);
  if (!isGoalTrader(user.id) || user.readOnly) return failure("Goals is shared by Branden and Cam.", 403);
  try {
    const db = getPool();
    if (!db) return failure("Goals storage is unavailable.", 503);
    const { rows } = await db.query<GoalEntry>(`select ${columns} from public.trading_goal_entries order by created_at desc, id`);
    return NextResponse.json({ entries: rows });
  } catch (error) {
    console.error("Goals load failed", error);
    return failure("Could not load Goals. Try again.", 500);
  }
}

export async function POST(request: Request) {
  const user = await getSessionUser();
  if (!user) return failure("Sign in to save Goals.", 401);
  if (!isGoalTrader(user.id) || user.readOnly) return failure("Goals is shared by Branden and Cam.", 403);

  let body: Record<string, unknown>;
  let data: GoalEntry["data"];
  try {
    body = record(await request.json());
    data = parseData(body.kind, body.data);
    for (const id of [body.id, body.parentId]) {
      if (id != null && (typeof id !== "string" || !uuid.test(id))) throw new Error("Invalid entry ID.");
    }
    if (body.id && (!Number.isInteger(body.revision) || Number(body.revision) < 1 || body.kind === "progress")) {
      throw new Error("Invalid edit.");
    }
    if (!body.id && (body.kind === "progress" || body.kind === "review") && !body.parentId) throw new Error("Choose a goal.");
    if (body.parentId && body.kind === "idea") throw new Error("Ideas cannot have a parent.");
  } catch (error) {
    return failure(error instanceof Error ? error.message : "Invalid entry.", 400);
  }

  try {
    const db = getPool();
    if (!db) return failure("Goals storage is unavailable.", 503);
    if (body.id) {
      const { rows } = await db.query<GoalEntry>(
        `update public.trading_goal_entries
         set data = case when kind in ('idea', 'goal') then data || $1::jsonb else $1::jsonb end,
             revision = revision + 1
         where id = $2 and kind = $3 and revision = $4
         and (kind <> 'review' or data->>'quarter' = $1::jsonb->>'quarter')
         returning ${columns}`,
        [data, body.id, body.kind, body.revision]
      );
      return rows[0] ? NextResponse.json({ entry: rows[0] }) : failure("This entry changed. Reload before saving your edit.", 409);
    }

    const { rows } = await db.query<GoalEntry>(
      `insert into public.trading_goal_entries (id, kind, parent_id, author, data)
       select $1, $2, $3, $4, $5
       where $3::uuid is null or exists (
         select 1 from public.trading_goal_entries
         where id = $3 and kind = case when $2 = 'goal' then 'idea' else 'goal' end
       )
       on conflict do nothing returning ${columns}`,
      [randomUUID(), body.kind, body.parentId ?? null, user.id, data]
    );
    return rows[0] ? NextResponse.json({ entry: rows[0] }, { status: 201 }) : failure("The source is unavailable or this quarter already has a review. Reload and try again.", 409);
  } catch (error) {
    console.error("Goals save failed", error);
    return failure("Could not save. Your form is still available.", 500);
  }
}

export async function DELETE(request: Request) {
  const user = await getSessionUser();
  if (!user) return failure("Sign in to delete Goals entries.", 401);
  if (!isGoalTrader(user.id) || user.readOnly) return failure("Goals is shared by Branden and Cam.", 403);

  const { id, kind, revision } = record(await request.json().catch(() => null));
  if (typeof id !== "string" || !uuid.test(id) || (kind !== "idea" && kind !== "goal")
    || typeof revision !== "number" || !Number.isInteger(revision) || revision < 1) {
    return failure("Choose a valid idea or goal to delete.", 400);
  }

  try {
    const db = getPool();
    if (!db) return failure("Goals storage is unavailable.", 503);
    const { rows } = await db.query<{ id: string }>(
      `with recursive root as (
         select id from public.trading_goal_entries where id = $1 and kind = $2 and revision = $3 for update
       ), descendants as (
         select id from root
         union all
         select child.id from public.trading_goal_entries child
         join descendants on child.parent_id = descendants.id
       )
       delete from public.trading_goal_entries
       where id in (select id from descendants)
       returning id`,
      [id, kind, revision]
    );
    if (!rows.length) return failure("This entry changed or was deleted. Reload before trying again.", 409);
    return NextResponse.json({ deletedIds: rows.map((row) => row.id) });
  } catch (error) {
    if (error && typeof error === "object" && "code" in error
      && (error.code === "23503" || error.code === "40P01" || error.code === "40001")) {
      return failure("Someone changed this entry or its linked items. Reload before trying again.", 409);
    }
    console.error("Goals delete failed", error);
    return failure("Could not delete this entry. Try again.", 500);
  }
}
