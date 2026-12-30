"use client";

import { useCallback, useEffect, useState, type FormEvent, type ReactNode } from "react";
import { goalScores, goalTraders, isProgressStatus, progressStatuses, quarterNumbers, type GoalEntry, type GoalTrader, type SavedGoal } from "@/lib/goals";
import "./goals-workspace.css";

const views = ["Brainstorm", "Goals", "Weekly Progress", "Quarterly Review"] as const;
type View = typeof views[number];
type SaveEntry = Pick<GoalEntry, "kind" | "data"> & Partial<Pick<GoalEntry, "id" | "revision" | "parentId">>;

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

function localDate(date = new Date()) {
  return new Date(date.getTime() - date.getTimezoneOffset() * 60_000).toISOString().slice(0, 10);
}

const fieldValue = (fields: FormData, name: string) => String(fields.get(name) ?? "");

export default function GoalsWorkspace({ trader }: { trader: GoalTrader }) {
  const [view, setView] = useState<View>("Brainstorm");
  const [entries, setEntries] = useState<GoalEntry[]>([]);
  const [loaded, setLoaded] = useState(false);
  const [loadError, setLoadError] = useState("");
  const [notice, setNotice] = useState("");
  const [ideaEdit, setIdeaEdit] = useState("");
  const [ideaFormVersion, setIdeaFormVersion] = useState(0);
  const [ideaTraderFilter, setIdeaTraderFilter] = useState("all");
  const [goalEdit, setGoalEdit] = useState<string | null>(null);
  const [sourceId, setSourceId] = useState("");
  const [owner, setOwner] = useState("all");
  const [progressGoalId, setProgressGoalId] = useState("");
  const [progressVersion, setProgressVersion] = useState(0);
  const [year, setYear] = useState("2027");
  const [quarter, setQuarter] = useState("1");
  const [reviewGoalId, setReviewGoalId] = useState("");

  const load = useCallback(async (signal?: AbortSignal) => {
    setLoadError("");
    try {
      const response = await fetch("/api/goals", { cache: "no-store", signal });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.error);
      setEntries((current) => {
        const byId = new Map(current.map((entry) => [entry.id, entry]));
        for (const entry of payload.entries as GoalEntry[]) {
          if ((byId.get(entry.id)?.revision ?? 0) <= entry.revision) byId.set(entry.id, entry);
        }
        return [...byId.values()].sort((a, b) => b.createdAt.localeCompare(a.createdAt));
      });
      setLoaded(true);
    } catch (error) {
      if (!signal?.aborted) setLoadError(error instanceof Error ? error.message : "Could not load Goals.");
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
      ? current.map((item) => item.id === entry.id ? entry : item)
      : [entry, ...current]);
    setNotice(message);
  }

  const ideas = entries.filter((entry) => entry.kind === "idea");
  const visibleIdeas = ideas.filter((idea) => ideaTraderFilter === "all" || (idea.data.owner ?? idea.author) === ideaTraderFilter);
  const goals = entries.filter((entry) => entry.kind === "goal");
  const visibleGoals = goals.filter((goal) => owner === "all" || goal.data.owner === owner);
  const editingIdea = ideas.find((idea) => idea.id === ideaEdit);
  const editingGoal = goals.find((goal) => goal.id === goalEdit);
  const isGoalEditorOpen = view === "Goals" && goalEdit !== null;
  const sourceIdea = ideas.find((idea) => idea.id === (editingGoal?.parentId ?? sourceId));
  const progressGoal = visibleGoals.find((goal) => goal.id === progressGoalId) ?? visibleGoals[0];
  const reviewQuarter = `${year}-Q${quarter}`;
  const reviews = entries.filter((entry) => entry.kind === "review").filter((entry) => entry.data.quarter === reviewQuarter);
  const progress = entries.filter((entry) => entry.kind === "progress");
  const today = localDate();
  const monday = new Date(`${today}T12:00:00`);
  monday.setDate(monday.getDate() - (monday.getDay() + 6) % 7);
  const weekStart = localDate(monday);
  const checkedInGoals = new Set(progress.filter((entry) => entry.data.date >= weekStart && entry.data.date <= today).map((entry) => entry.parentId));
  const checkInCount = visibleGoals.filter((goal) => checkedInGoals.has(goal.id)).length;
  const reviewFor = (goal: SavedGoal) => reviews.find((entry) => entry.parentId === goal.id);
  const scoreOrder = [...visibleGoals].sort((a, b) => (reviewFor(a)?.data.score ?? 5) - (reviewFor(b)?.data.score ?? 5));
  const reviewGoal = visibleGoals.find((goal) => goal.id === reviewGoalId);
  const currentReview = reviewGoal && reviewFor(reviewGoal);
  const updates = progress.filter((entry) => entry.parentId === progressGoal?.id)
    .sort((a, b) => b.data.date.localeCompare(a.data.date));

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
          </Editor>
        )}

        {loaded && view === "Goals" && !isGoalEditorOpen && (
          <div className="goals-stack">
            <div><button type="button" onClick={() => openGoal("")}>New goal</button></div>
            {visibleGoals.length === 0 && <p className="goals-card">No goals for this trader selection. Create one here or start from a brainstorm.</p>}
            {visibleGoals.map((goal) => {
              const source = ideas.find((idea) => idea.id === goal.parentId);
              const latest = progress.filter((entry) => entry.parentId === goal.id)
                .sort((a, b) => b.data.date.localeCompare(a.data.date))[0];
              return (
                <article key={goal.id} className="goals-card">
                  <h4>{goal.data.title}</h4>
                  <p className="goals-meta">{goalTraders[goal.data.owner]} · Due {goal.data.due}</p>
                  <p className="goals-text">{goal.data.description}</p>
                  <p className="goals-text"><strong>Success criteria</strong> · {goal.data.measure}</p>
                  {goal.data.habits && <p className="goals-text"><strong>Habits and actions</strong> · {goal.data.habits}</p>}
                  {source && <p className="goals-meta">From brainstorm · {source.data.title}</p>}
                  <dl className="goals-milestones">
                    {quarterNumbers.map((number) => (
                      <div key={number}>
                        <dt>Q{number} {goal.data.due.slice(0, 4)}</dt>
                        <dd>{goal.data.milestones[number - 1] || "Unplanned"}</dd>
                      </div>
                    ))}
                  </dl>
                  {latest?.data.status && <p className="goals-text"><strong>Latest check-in</strong> · {progressStatuses[latest.data.status]}</p>}
                  {latest?.data.result && <p className="goals-text"><strong>Latest result</strong> · {latest.data.result}</p>}
                  <div className="goals-actions">
                    <button type="button" className="ghost-button" onClick={() => openGoal(goal.id)}>Edit goal</button>
                    <button type="button" className="ghost-button" onClick={() => { setProgressGoalId(goal.id); show("Weekly Progress"); }}>Track progress</button>
                  </div>
                </article>
              );
            })}
          </div>
        )}

        {loaded && view === "Weekly Progress" && (
          progressGoal ? (
            <div className="goals-stack">
              <p className="goals-meta" role="status">{checkInCount} of {visibleGoals.length} goals checked in this week</p>
              <label>Goal
                <select value={progressGoal.id} onChange={(event) => setProgressGoalId(event.target.value)}>
                  {visibleGoals.map((goal) => (
                    <option key={goal.id} value={goal.id}>
                      {goal.data.title} · {goalTraders[goal.data.owner]}{checkedInGoals.has(goal.id) ? " · Checked in" : ""}
                    </option>
                  ))}
                </select>
              </label>
              <p className="goals-text"><strong>Success criteria</strong> · {progressGoal.data.measure}</p>
              {progressGoal.data.habits && <p className="goals-text"><strong>Habits and actions</strong> · {progressGoal.data.habits}</p>}
              <div className="goals-columns">
                <Editor key={`${progressGoal.id}-${progressVersion}`} title="Weekly check-in" onSave={async (fields) => {
                  const status = fieldValue(fields, "status");
                  if (!isProgressStatus(status)) throw new Error("Choose a progress status.");
                  await save({
                    kind: "progress", parentId: progressGoal.id,
                    data: { date: fieldValue(fields, "date"), status, result: fieldValue(fields, "result"), notes: fieldValue(fields, "notes"), nextStep: fieldValue(fields, "nextStep") }
                  }, "Weekly check-in saved.");
                  setProgressVersion((version) => version + 1);
                }}>
                  <div className="goals-pair">
                    <label>Status
                      <select name="status" defaultValue="" required>
                        <option value="" disabled>Choose a status</option>
                        {Object.entries(progressStatuses).map(([id, label]) => <option key={id} value={id}>{label}</option>)}
                      </select>
                    </label>
                    <label>Update date<input name="date" type="date" defaultValue={today} required /></label>
                  </div>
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
                  {updates.map((update) => (
                    <article className="goals-card" key={update.id}>
                      <div className="goals-section-heading">
                        <h4>{update.data.date}</h4>
                        {update.data.status && <strong className="goals-score">{progressStatuses[update.data.status]}</strong>}
                      </div>
                      <p className="goals-meta">{goalTraders[update.author]}</p>
                      {update.data.result && <p className="goals-text">{update.data.result}</p>}
                      {update.data.notes && <p className="goals-text">{update.data.notes}</p>}
                      {update.data.nextStep && <p className="goals-text"><strong>Next step</strong> · {update.data.nextStep}</p>}
                    </article>
                  ))}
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
            <p className="goals-meta">Score each goal against its milestone or success criteria. Lowest scores appear first. Unscored goals appear last.</p>
            {reviewGoal && /^\d{4}$/.test(year) && (
              <Editor key={`${reviewGoal.id}-${reviewQuarter}-${currentReview?.revision ?? 0}`} title={`Score ${reviewGoal.data.title} · Q${quarter} ${year}`} onCancel={() => setReviewGoalId("")}
                onSave={async (fields) => {
                  await save({
                    kind: "review", parentId: reviewGoal.id, id: currentReview?.id, revision: currentReview?.revision,
                    data: { quarter: reviewQuarter, score: Number(fieldValue(fields, "score")), evidence: fieldValue(fields, "evidence"), nextFocus: fieldValue(fields, "nextFocus") }
                  }, "Quarterly review saved.");
                  setReviewGoalId("");
                }}>
                <p className="goals-text">{(reviewGoal.data.due.slice(0, 4) === year && reviewGoal.data.milestones[Number(quarter) - 1]) || reviewGoal.data.measure}</p>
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
              return (
                <article key={goal.id} className="goals-card">
                  <div className="goals-section-heading">
                    <h4>{goal.data.title}</h4>
                    <strong className="goals-score">{review ? `${review.data.score}/4 · ${goalScores[review.data.score]}` : "Unscored"}</strong>
                  </div>
                  <p className="goals-meta">{goalTraders[goal.data.owner]}</p>
                  {review && <>
                    <p className="goals-text">{review.data.evidence}</p>
                    <p className="goals-text"><strong>Next-quarter focus</strong> · {review.data.nextFocus}</p>
                  </>}
                  <button className="ghost-button" type="button" disabled={!/^\d{4}$/.test(year)} onClick={() => setReviewGoalId(goal.id)}>
                    {review ? "Edit review" : "Score goal"}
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
