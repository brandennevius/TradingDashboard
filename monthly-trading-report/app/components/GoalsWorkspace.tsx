"use client";

import { useCallback, useEffect, useRef, useState, type FormEvent, type ReactNode } from "react";
import {
  calendarQuarter, goalMilestone, goalScores, goalTraders, isMilestonePercent, isProgressStatus, progressStatuses, quarterKey, quarterNumbers,
  type GoalEntry, type GoalTrader, type Review, type SavedGoal, type SavedProgress
} from "@/lib/goals";
import "./goals-workspace.css";

const views = ["Brainstorm", "Goals", "Check-ins", "Quarterly Review"] as const;
type View = typeof views[number];
type SaveEntry = Pick<GoalEntry, "kind" | "data"> & Partial<Pick<GoalEntry, "id" | "revision" | "parentId">>;
type DeletableEntry = Extract<GoalEntry, { kind: "idea" | "goal" }>;

function Field({ label, name, value, multiline, required = false, placeholder }: {
  label: string;
  name: string;
  value?: string;
  multiline?: boolean;
  required?: boolean;
  placeholder?: string;
}) {
  return (
    <label>
      {label}
      {multiline
        ? <textarea name={name} defaultValue={value} required={required} maxLength={name === "notes" || name === "description" || name === "evidence" ? 8000 : 2000} placeholder={placeholder} rows={3} />
        : <input name={name} defaultValue={value} required={required} maxLength={160} placeholder={placeholder} />}
    </label>
  );
}

function Editor({ title, onSave, children, onCancel }: {
  title: string;
  onSave: (fields: FormData) => Promise<void>;
  children: ReactNode;
  onCancel?: () => void;
}) {
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const fields = new FormData(event.currentTarget);
    setError("");
    setBusy(true);
    try {
      await onSave(fields);
    } catch (error) {
      setError(error instanceof Error ? error.message : "Could not save. Try again.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <form className="goals-card" onSubmit={submit}>
      <h4>{title}</h4>
      <fieldset disabled={busy}>
        {children}
        {error && <p role="alert" className="error">{error}</p>}
        <div className="goals-actions">
          <button type="submit">{busy ? "Saving…" : "Save"}</button>
          {onCancel && <button type="button" className="ghost-button" onClick={onCancel}>Cancel</button>}
        </div>
      </fieldset>
    </form>
  );
}

function localDate() {
  const date = new Date();
  return new Date(date.getTime() - date.getTimezoneOffset() * 60_000).toISOString().slice(0, 10);
}

const fieldValue = (fields: FormData, name: string) => String(fields.get(name) ?? "");

function ProgressMeter({ value, max, label }: { value: number; max: number; label: string }) {
  const percent = Math.round((value / max) * 1000) / 10;
  return (
    <div className="goals-meter">
      <div className="goals-meter-label">
        <p className="goals-meta">{label}</p>
        <strong>{percent}%</strong>
      </div>
      <progress value={value} max={max} aria-label={label} />
    </div>
  );
}

function milestonePercent(target: string, updates: SavedProgress[], review?: Review) {
  if (target && review?.milestone === target && review.score === 4) return 100;
  return updates.find((entry) => entry.data.milestoneProgress?.target === target)?.data.milestoneProgress?.percent;
}

function MilestoneMeter({ value, label = "Milestone progress" }: { value: number | undefined; label?: string }) {
  return <ProgressMeter value={value ?? 0} max={100} label={value === undefined ? "No % logged" : label} />;
}

function CheckInCard({ entry }: { entry: SavedProgress }) {
  const { date, status, milestoneProgress, result, notes, nextStep } = entry.data;
  return (
    <article className="goals-card">
      <div className="goals-section-heading">
        <h4>{date}</h4>
        {status && <strong className="goals-progress-status" data-status={status}>{progressStatuses[status]}</strong>}
      </div>
      <p className="goals-meta">{goalTraders[entry.author]}</p>
      {milestoneProgress && <p className="goals-text"><strong>Milestone progress · {milestoneProgress.percent}%</strong> · {milestoneProgress.target}</p>}
      {result && <p className="goals-text">{result}</p>}
      {notes && <p className="goals-text">{notes}</p>}
      {nextStep && <p className="goals-text"><strong>Next step</strong> · {nextStep}</p>}
    </article>
  );
}

function QuarterCheckIns({ year, quarter, updates }: { year: string; quarter: number; updates: SavedProgress[] }) {
  return (
    <div className="goals-stack">
      <dl className="goals-milestones goals-quarter-months">
        {[1, 2, 3].map((offset) => {
          const month = `${year}-${String((quarter - 1) * 3 + offset).padStart(2, "0")}`;
          const label = new Intl.DateTimeFormat("en-US", { month: "short" }).format(new Date(`${month}-01T12:00:00`));
          const latest = updates.find((entry) => entry.data.date.startsWith(month));
          const status = latest?.data.status;
          return (
            <div key={month}>
              <dt>{label}</dt>
              <dd>{status ? <span className="goals-progress-status" data-status={status}>{progressStatuses[status]}</span>
                : <span className="goals-meta">{latest ? "Checked in" : "No check-in"}</span>}</dd>
            </div>
          );
        })}
      </dl>
      {updates.length > 0 && (
        <details className="goals-check-in-details" open>
          <summary>{updates.length} {updates.length === 1 ? "check-in" : "check-ins"} this quarter</summary>
          <div className="goals-stack">
            {updates.map((update) => <CheckInCard key={update.id} entry={update} />)}
          </div>
        </details>
      )}
    </div>
  );
}

export default function GoalsWorkspace({ trader }: { trader: GoalTrader }) {
  const [view, setView] = useState<View>("Brainstorm");
  const [entries, setEntries] = useState<GoalEntry[]>([]);
  const [loaded, setLoaded] = useState(false);
  const [loadError, setLoadError] = useState("");
  const [notice, setNotice] = useState("");
  const [deleting, setDeleting] = useState(false);
  const [ideaEdit, setIdeaEdit] = useState("");
  const [ideaFormVersion, setIdeaFormVersion] = useState(0);
  const [ideaTraderFilter, setIdeaTraderFilter] = useState("all");
  const [goalEdit, setGoalEdit] = useState<string | null>(null);
  const [sourceId, setSourceId] = useState("");
  const [owner, setOwner] = useState("all");
  const [progressGoalId, setProgressGoalId] = useState("");
  const [progressVersion, setProgressVersion] = useState(0);
  const [checkInDate, setCheckInDate] = useState(localDate);
  const [year, setYear] = useState(() => localDate().slice(0, 4));
  const [quarter, setQuarter] = useState(() => String(calendarQuarter(localDate())));
  const [reviewGoalId, setReviewGoalId] = useState("");
  const loadVersion = useRef(0);

  const load = useCallback(async (signal?: AbortSignal) => {
    const version = ++loadVersion.current;
    setLoadError("");
    try {
      const response = await fetch("/api/goals", { cache: "no-store", signal });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.error);
      if (signal?.aborted || version !== loadVersion.current) return;
      setEntries(payload.entries);
      setLoaded(true);
    } catch (error) {
      if (!signal?.aborted && version === loadVersion.current) {
        setLoadError(error instanceof Error ? error.message : "Could not load Goals.");
      }
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    void load(controller.signal);
    return () => controller.abort();
  }, [load]);

  async function save(input: SaveEntry, message: string) {
    const response = await fetch("/api/goals", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(input)
    });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error);
    const entry: GoalEntry = payload.entry;
    setEntries((current) => current.some((item) => item.id === entry.id)
      ? current.map((item) => item.id === entry.id && item.revision <= entry.revision ? entry : item)
      : [entry, ...current]);
    setNotice(message);
    void load();
  }

  async function remove(entry: DeletableEntry) {
    const descendants = entry.kind === "idea" ? "its linked goals, check-ins, and reviews" : "its check-ins and reviews";
    if (!window.confirm(`Delete “${entry.data.title}” and ${descendants}? This is permanent.`)) return;

    setDeleting(true);
    setNotice("");
    setLoadError("");
    try {
      const response = await fetch("/api/goals", {
        method: "DELETE",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ id: entry.id, kind: entry.kind, revision: entry.revision })
      });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.error);
      const deleted = new Set<string>(payload.deletedIds);
      setEntries((current) => current.filter((item) => !deleted.has(item.id)));
      setNotice(entry.kind === "idea" ? "Idea deleted." : "Goal deleted.");
      void load();
    } catch (error) {
      setLoadError(error instanceof Error ? error.message : "Could not delete this entry.");
    } finally {
      setDeleting(false);
    }
  }

  const ideas = entries.filter((entry) => entry.kind === "idea");
  const visibleIdeas = ideas.filter((idea) => ideaTraderFilter === "all" || (idea.data.owner ?? idea.author) === ideaTraderFilter);
  const goals = entries.filter((entry) => entry.kind === "goal");
  const visibleGoals = goals.filter((goal) => owner === "all" || goal.data.owner === owner);
  const editingIdea = ideas.find((idea) => idea.id === ideaEdit);
  const editingGoal = goals.find((goal) => goal.id === goalEdit);
  const sourceIdea = ideas.find((idea) => idea.id === (editingGoal?.parentId ?? sourceId));
  const isGoalEditorOpen = view === "Goals" && (Boolean(editingGoal) || (goalEdit === "" && (!sourceId || Boolean(sourceIdea))));
  const progressGoal = visibleGoals.find((goal) => goal.id === progressGoalId) ?? visibleGoals[0];
  const reviewQuarter = `${year}-Q${quarter}`;
  const reviews = entries.filter((entry) => entry.kind === "review");
  const progress = entries.filter((entry) => entry.kind === "progress")
    .sort((a, b) => b.data.date.localeCompare(a.data.date) || b.createdAt.localeCompare(a.createdAt));
  const progressDate = /^\d{4}-\d{2}-\d{2}$/.test(checkInDate) ? checkInDate : localDate();
  const progressMonth = progressDate.slice(0, 7);
  const progressMonthLabel = new Intl.DateTimeFormat("en-US", { month: "long", year: "numeric" })
    .format(new Date(`${progressMonth}-01T12:00:00`));
  const activeGoals = visibleGoals.filter((goal) => !goal.data.completed);
  const checkedInGoals = new Set(progress.filter((entry) => entry.data.date.startsWith(progressMonth)).map((entry) => entry.parentId));
  const checkInCount = activeGoals.filter((goal) => checkedInGoals.has(goal.id)).length;
  const reviewFor = (goal: SavedGoal, period = reviewQuarter) => reviews.find((entry) => entry.parentId === goal.id && entry.data.quarter === period);
  const scoreOrder = [...visibleGoals].sort((a, b) => (reviewFor(a)?.data.score ?? 5) - (reviewFor(b)?.data.score ?? 5));
  const reviewGoal = visibleGoals.find((goal) => goal.id === reviewGoalId);
  const currentReview = reviewGoal && reviewFor(reviewGoal);
  const updates = progress.filter((entry) => entry.parentId === progressGoal?.id);
  const progressMilestone = progressGoal && goalMilestone(progressGoal.data, progressDate.slice(0, 4), calendarQuarter(progressDate));
  const progressQuarter = quarterKey(progressDate);
  const checkInPercent = progressGoal && progressMilestone
    ? milestonePercent(progressMilestone, updates.filter((entry) => quarterKey(entry.data.date) === progressQuarter), reviewFor(progressGoal, progressQuarter)?.data)
    : undefined;
  const reviewMilestone = reviewGoal && goalMilestone(reviewGoal.data, year, Number(quarter));
  const reviewUpdates = progress.filter((entry) => entry.parentId === reviewGoal?.id && quarterKey(entry.data.date) === reviewQuarter);

  function show(next: View) {
    setNotice("");
    setView(next);
    void load();
  }

  function openGoal(id: string, source = "") {
    setGoalEdit(id);
    setSourceId(source);
  }

  return (
    <section className="goals-workspace" aria-labelledby="goals-heading">
      <nav className="goals-nav" aria-label="Goals sections">
        {views.map((item) => (
          <button key={item} type="button" aria-current={view === item ? "page" : undefined} onClick={() => show(item)}>
            {item}
          </button>
        ))}
      </nav>
      <div className="goals-main">
        <header className="report-page-intro">
          <div>
            <h2 id="goals-heading">Goals</h2>
            <p>Shared workspace for Branden and Cam</p>
          </div>
        </header>
        <div className="goals-section-heading">
          <h3>{view}</h3>
          {loaded && view !== "Brainstorm" && !isGoalEditorOpen && (
            <label>Filter by trader
              <select value={owner} onChange={(event) => setOwner(event.target.value)}>
                <option value="all">Both traders</option>
                <option value="branden">Branden</option>
                <option value="cam">Cam</option>
              </select>
            </label>
          )}
        </div>
        {notice && <p role="status" className="goals-message">{notice}</p>}
        {loadError && (
          <div className="goals-message" role="alert">
            {loadError} <button type="button" className="ghost-button" onClick={() => void load()}>Reload</button>
          </div>
        )}
        {!loaded && !loadError && <p role="status">Loading workspace…</p>}

        {loaded && view === "Brainstorm" && (
          <div className="goals-columns">
            <Editor key={editingIdea ? `${editingIdea.id}-${editingIdea.revision}` : ideaFormVersion} title={editingIdea ? "Edit idea" : "Capture an idea"}
              onCancel={editingIdea ? () => setIdeaEdit("") : undefined}
              onSave={async (fields) => {
                const ideaTrader = fieldValue(fields, "owner") as GoalTrader;
                await save({
                  kind: "idea", id: editingIdea?.id, revision: editingIdea?.revision,
                  data: {
                    title: fieldValue(fields, "title"), notes: fieldValue(fields, "notes"),
                    owner: ideaTrader
                  }
                }, "Idea saved.");
                setIdeaTraderFilter((current) => current === ideaTrader ? current : "all");
                setIdeaEdit("");
                setIdeaFormVersion((version) => version + 1);
              }}>
              <Field name="title" label="Idea" value={editingIdea?.data.title} placeholder="What would you like to improve?" required />
              <label>Trader
                <select name="owner" defaultValue={editingIdea?.data.owner ?? editingIdea?.author ?? trader}>
                  {Object.entries(goalTraders).map(([id, name]) => <option key={id} value={id}>{name}</option>)}
                </select>
              </label>
              <Field name="notes" label="Brainstorm notes" value={editingIdea?.data.notes} placeholder="What prompted it? What could success look like?" multiline />
            </Editor>
            <div className="goals-stack">
              <label className="goals-idea-filter">Filter by trader
                <select value={ideaTraderFilter} onChange={(event) => setIdeaTraderFilter(event.target.value)}>
                  <option value="all">Both traders</option>
                  {Object.entries(goalTraders).map(([id, name]) => <option key={id} value={id}>{name}</option>)}
                </select>
              </label>
              {visibleIdeas.length === 0 && <p className="goals-card">{ideas.length ? "No saved ideas for this trader." : "Saved ideas from both traders will appear here."}</p>}
              {visibleIdeas.map((idea) => {
                const linked = goals.filter((goal) => goal.parentId === idea.id);
                const ideaTrader = idea.data.owner ?? idea.author;
                return (
                  <details className="goals-card goals-idea" key={idea.id}>
                    <summary>
                      <span className="goals-idea-title">{idea.data.title}</span>
                      <span className="goals-meta">{goalTraders[ideaTrader]}</span>
                      <span className="goals-idea-caret" aria-hidden="true" />
                    </summary>
                    <div className="goals-idea-body goals-stack">
                      <p className="goals-meta">
                        {ideaTrader !== idea.author && `Captured by ${goalTraders[idea.author]} · `}
                        {idea.createdAt.slice(0, 10)}
                      </p>
                      {idea.data.notes && <p className="goals-text">{idea.data.notes}</p>}
                      {linked.length > 0 && <p className="goals-meta">Linked goals · {linked.map((goal) => goal.data.title).join(", ")}</p>}
                      <div className="goals-actions">
                        <button className="ghost-button" type="button" onClick={() => setIdeaEdit(idea.id)}>Edit idea</button>
                        <button className="ghost-button" type="button" onClick={() => { openGoal("", idea.id); show("Goals"); }}>Create goal</button>
                        <button className="danger-button" type="button" disabled={deleting} onClick={() => void remove(idea)}>Delete idea</button>
                      </div>
                    </div>
                  </details>
                );
              })}
            </div>
          </div>
        )}

        {loaded && isGoalEditorOpen && (
          <Editor key={editingGoal ? `${editingGoal.id}-${editingGoal.revision}` : sourceId} title={editingGoal ? "Edit goal" : "Define a goal"} onCancel={() => setGoalEdit(null)}
            onSave={async (fields) => {
              const assignedTrader = fieldValue(fields, "owner") as GoalTrader;
              await save({
                kind: "goal", id: editingGoal?.id, revision: editingGoal?.revision, parentId: sourceIdea?.id,
                data: {
                  title: fieldValue(fields, "title"), description: fieldValue(fields, "description"), measure: fieldValue(fields, "measure"),
                  habits: fieldValue(fields, "habits"),
                  completed: fields.has("completed"),
                  owner: assignedTrader, due: fieldValue(fields, "due"),
                  milestones: quarterNumbers.map((number) => fieldValue(fields, `milestone${number}`))
                }
              }, "Goal saved.");
              setOwner((current) => current === assignedTrader ? current : "all");
              setGoalEdit(null);
            }}>
            {sourceIdea && <p className="goals-meta">From brainstorm · {sourceIdea.data.title}</p>}
            <Field name="title" label="Goal name" required value={editingGoal?.data.title ?? sourceIdea?.data.title} />
            <Field name="description" label="Description" multiline required value={editingGoal?.data.description ?? sourceIdea?.data.notes} />
            <Field name="measure" label="How will you know it’s met?" multiline required value={editingGoal?.data.measure} placeholder="A metric and target, or evidence that the work is complete" />
            <Field name="habits" label="Habits and actions" multiline value={editingGoal?.data.habits} placeholder="What will you do, and how often? E.g. Record the entry trigger, stop, and risk before every order." />
            <div className="goals-pair">
              <label>Assigned trader
                <select name="owner" defaultValue={editingGoal?.data.owner ?? sourceIdea?.data.owner ?? sourceIdea?.author ?? trader}>
                  <option value="branden">Branden</option><option value="cam">Cam</option>
                </select>
              </label>
              <label>Target date<input name="due" type="date" required defaultValue={editingGoal?.data.due ?? "2027-12-31"} /></label>
            </div>
            <p className="goals-meta">Quarterly milestones for the target date’s calendar year</p>
            <div className="goals-pair">
              {quarterNumbers.map((number) => <Field key={number} name={`milestone${number}`} label={`Q${number} milestone`} multiline value={editingGoal?.data.milestones[number - 1]} />)}
            </div>
            {editingGoal && (
              <label className="goals-completion-control">
                <input type="checkbox" name="completed" defaultChecked={editingGoal.data.completed} />
                Annual success criteria met
              </label>
            )}
          </Editor>
        )}

        {loaded && view === "Goals" && !isGoalEditorOpen && (
          <div className="goals-stack">
            <div><button type="button" onClick={() => openGoal("")}>New goal</button></div>
            {visibleGoals.length === 0 && <p className="goals-card">No goals for this trader selection. Create one here or start from a brainstorm.</p>}
            {visibleGoals.map((goal) => {
              const source = ideas.find((idea) => idea.id === goal.parentId);
              const goalUpdates = progress.filter((entry) => entry.parentId === goal.id);
              const latest = goalUpdates[0];
              const goalYear = goal.data.due.slice(0, 4);
              const milestones = quarterNumbers.map((number) => {
                const target = goalMilestone(goal.data, goalYear, number);
                const period = `${goalYear}-Q${number}`;
                const review = reviewFor(goal, period);
                const sameTarget = Boolean(target && review?.data.milestone === target);
                const percent = target ? milestonePercent(target, goalUpdates.filter((entry) => quarterKey(entry.data.date) === period), review?.data) : undefined;
                return { number, target, review, sameTarget, met: sameTarget && review?.data.score === 4, percent };
              });
              const planned = milestones.filter((milestone) => milestone.target);
              const metCount = planned.filter((milestone) => milestone.met).length;
              const totalProgress = planned.reduce((total, milestone) => total + (milestone.percent ?? 0), 0);
              const nextMilestone = planned.find((milestone) => !milestone.met);
              return (
                <article key={goal.id} className="goals-card">
                  <div className="goals-section-heading">
                    <h4>{goal.data.title}</h4>
                    {goal.data.completed && <strong className="goals-progress-status" data-status="complete">Annual goal complete</strong>}
                  </div>
                  <p className="goals-meta">{goalTraders[goal.data.owner]} · Due {goal.data.due}</p>
                  <p className="goals-text">{goal.data.description}</p>
                  <p className="goals-text"><strong>Success criteria</strong> · {goal.data.measure}</p>
                  {goal.data.habits && <p className="goals-text"><strong>Habits and actions</strong> · {goal.data.habits}</p>}
                  {source && <p className="goals-meta">From brainstorm · {source.data.title}</p>}
                  {planned.length > 0 && (
                    <div className="goals-meter">
                      <ProgressMeter value={totalProgress} max={planned.length * 100} label="Annual milestone progress" />
                      <p className="goals-meta">{metCount} of {planned.length} planned milestones met</p>
                    </div>
                  )}
                  {!goal.data.completed && nextMilestone && <p className="goals-text"><strong>Next milestone · Q{nextMilestone.number}</strong> · {nextMilestone.target}</p>}
                  <dl className="goals-milestones">
                    {milestones.map((milestone) => (
                      <div key={milestone.number} className={milestone.met ? "goals-milestone-met" : undefined}>
                        <dt>Q{milestone.number} {goalYear}</dt>
                        <dd>{milestone.target || "Unplanned"}</dd>
                        {milestone.target && (
                          <dd className="goals-milestone-progress">
                            <MilestoneMeter value={milestone.percent} label="Progress" />
                            <p className="goals-meta">{milestone.sameTarget && milestone.review ? goalScores[milestone.review.data.score] : "Awaiting review"}</p>
                            <button className="ghost-button goals-milestone-link" type="button" onClick={() => {
                              setYear(goalYear);
                              setQuarter(String(milestone.number));
                              setReviewGoalId(goal.id);
                              show("Quarterly Review");
                            }}>Review Q{milestone.number}</button>
                          </dd>
                        )}
                      </div>
                    ))}
                  </dl>
                  {latest?.data.status && <p className="goals-text"><strong>Latest check-in</strong> · {progressStatuses[latest.data.status]}</p>}
                  {latest?.data.result && <p className="goals-text"><strong>Latest result</strong> · {latest.data.result}</p>}
                  <div className="goals-actions">
                    <button type="button" className="ghost-button" onClick={() => openGoal(goal.id)}>Edit goal</button>
                    <button type="button" className="ghost-button" onClick={() => { setProgressGoalId(goal.id); show("Check-ins"); }}>Track progress</button>
                    <button type="button" className="danger-button" disabled={deleting} onClick={() => void remove(goal)}>Delete goal</button>
                  </div>
                </article>
              );
            })}
          </div>
        )}

        {loaded && view === "Check-ins" && (
          progressGoal ? (
            <div className="goals-stack">
              {activeGoals.length > 0 && <ProgressMeter value={checkInCount} max={activeGoals.length}
                label={`${checkInCount} of ${activeGoals.length} active goals checked in for ${progressMonthLabel}`} />}
              <label>Goal
                <select value={progressGoal.id} onChange={(event) => setProgressGoalId(event.target.value)}>
                  {visibleGoals.map((goal) => (
                    <option key={goal.id} value={goal.id}>
                      {goal.data.title} · {goalTraders[goal.data.owner]}{goal.data.completed ? " · Complete" : checkedInGoals.has(goal.id) ? " · Checked in" : ""}
                    </option>
                  ))}
                </select>
              </label>
              <p className="goals-text"><strong>Success criteria</strong> · {progressGoal.data.measure}</p>
              {progressGoal.data.habits && <p className="goals-text"><strong>Habits and actions</strong> · {progressGoal.data.habits}</p>}
              <div className="goals-columns">
                <Editor key={`${progressGoal.id}-${progressVersion}`} title="Log a check-in" onSave={async (fields) => {
                  const status = fieldValue(fields, "status");
                  if (!isProgressStatus(status)) throw new Error("Choose a progress status.");
                  const value = fieldValue(fields, "milestonePercent");
                  const percent = value === "" ? undefined : Number(value);
                  if (percent !== undefined && !isMilestonePercent(percent)) throw new Error("Enter a whole-number milestone percentage from 0 to 100.");
                  await save({
                    kind: "progress", parentId: progressGoal.id,
                    data: {
                      date: fieldValue(fields, "date"), status,
                      milestoneProgress: progressMilestone && percent !== undefined ? { target: progressMilestone, percent } : undefined,
                      result: fieldValue(fields, "result"), notes: fieldValue(fields, "notes"), nextStep: fieldValue(fields, "nextStep")
                    }
                  }, "Check-in saved.");
                  setProgressVersion((version) => version + 1);
                }}>
                  <div className="goals-pair">
                    <label>Status
                      <select name="status" defaultValue="" required>
                        <option value="" disabled>Choose a status</option>
                        {Object.entries(progressStatuses).map(([id, label]) => (
                          <option key={id} value={id}>{id === "complete" ? "Complete (ready for review)" : label}</option>
                        ))}
                      </select>
                    </label>
                    <label>Update date<input name="date" type="date" value={checkInDate} onChange={(event) => setCheckInDate(event.target.value)} required /></label>
                  </div>
                  <div className="goals-review-target">
                    <h5>Q{calendarQuarter(progressDate)} {progressDate.slice(0, 4)} milestone</h5>
                    <p className="goals-text">{progressMilestone || "No milestone planned for this quarter."}</p>
                    {progressMilestone && <MilestoneMeter value={checkInPercent} />}
                  </div>
                  {progressMilestone && (
                    <label key={`${progressQuarter}:${progressMilestone}`}>Milestone completion % (optional)
                      <input name="milestonePercent" type="number" inputMode="numeric" min="0" max="100" step="1" placeholder="0–100" />
                    </label>
                  )}
                  <Field name="result" label="Result or evidence (optional)" multiline placeholder="E.g. Followed my checklist on 8 of 10 trades." />
                  <details className="goals-check-in-details">
                    <summary>Notes and next step</summary>
                    <div className="goals-stack">
                      <Field name="notes" label="Notes" multiline />
                      <Field name="nextStep" label="Next step" multiline />
                    </div>
                  </details>
                </Editor>
                <div className="goals-stack">
                  {updates.length === 0 && <p className="goals-card">No progress updates yet.</p>}
                  {updates.map((update) => <CheckInCard key={update.id} entry={update} />)}
                </div>
              </div>
            </div>
          ) : <p className="goals-card">Create a goal for the selected trader to start logging progress.</p>
        )}

        {loaded && view === "Quarterly Review" && (
          <div className="goals-stack">
            <div className="goals-actions">
              <label>Year<input type="number" min="2000" max="9999" value={year} onChange={(event) => setYear(event.target.value)} /></label>
              <label>Quarter<select value={quarter} onChange={(event) => setQuarter(event.target.value)}>
                {quarterNumbers.map((number) => <option key={number} value={number}>Q{number}</option>)}
              </select></label>
            </div>
            <p className="goals-meta">A score of 4 confirms a planned milestone and updates the annual milestone count.</p>
            {reviewGoal && /^\d{4}$/.test(year) && (
              <Editor key={`${reviewGoal.id}-${reviewQuarter}-${currentReview?.revision ?? 0}`} title={`Score ${reviewGoal.data.title} · Q${quarter} ${year}`} onCancel={() => setReviewGoalId("")}
                onSave={async (fields) => {
                  await save({
                    kind: "review", parentId: reviewGoal.id, id: currentReview?.id, revision: currentReview?.revision,
                    data: {
                      quarter: reviewQuarter, milestone: reviewMilestone || undefined, score: Number(fieldValue(fields, "score")),
                      evidence: fieldValue(fields, "evidence"), nextFocus: fieldValue(fields, "nextFocus")
                    }
                  }, "Quarterly review saved.");
                  setReviewGoalId("");
                }}>
                <div className="goals-review-target">
                  <h5>{reviewMilestone ? "Planned milestone" : "Annual success criteria"}</h5>
                  <p className="goals-text">{reviewMilestone || reviewGoal.data.measure}</p>
                  {reviewMilestone && <MilestoneMeter value={milestonePercent(reviewMilestone, reviewUpdates, currentReview?.data)} />}
                </div>
                <QuarterCheckIns year={year} quarter={Number(quarter)} updates={reviewUpdates} />
                <label>Score
                  <select name="score" defaultValue={currentReview?.data.score ?? ""} required>
                    <option value="" disabled>Choose a score</option>
                    {goalScores.map((label, score) => <option key={label} value={score}>{score} · {label}</option>)}
                  </select>
                </label>
                <Field name="evidence" label="Evidence and lessons" value={currentReview?.data.evidence} multiline required />
                <Field name="nextFocus" label="Next-quarter focus" value={currentReview?.data.nextFocus} multiline required />
              </Editor>
            )}
            {scoreOrder.length === 0 && <p className="goals-card">Goals for the selected trader will appear here.</p>}
            {scoreOrder.map((goal) => {
              const review = reviewFor(goal);
              const target = goalMilestone(goal.data, year, Number(quarter));
              return (
                <article key={goal.id} className="goals-card">
                  <div className="goals-section-heading">
                    <h4>{goal.data.title}</h4>
                    <strong className="goals-score">{review ? `${review.data.score}/4 · ${goalScores[review.data.score]}` : "Unscored"}</strong>
                  </div>
                  <p className="goals-meta">{goalTraders[goal.data.owner]}</p>
                  {target && <p className="goals-text"><strong>Planned milestone</strong> · {target}</p>}
                  {review?.data.milestone && review.data.milestone !== target && (
                    <p className="goals-meta">Previously reviewed milestone · {review.data.milestone}</p>
                  )}
                  {review && <>
                    <p className="goals-text">{review.data.evidence}</p>
                    <p className="goals-text"><strong>Next-quarter focus</strong> · {review.data.nextFocus}</p>
                  </>}
                  <button className="ghost-button" type="button" disabled={!/^\d{4}$/.test(year)} onClick={() => setReviewGoalId(goal.id)}>
                    {review ? "Edit review" : target ? "Score milestone" : "Score goal"}
                  </button>
                </article>
              );
            })}
          </div>
        )}
      </div>
    </section>
  );
}
