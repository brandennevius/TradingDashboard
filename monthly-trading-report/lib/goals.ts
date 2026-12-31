export const goalTraders = { branden: "Branden", cam: "Cam" } as const;
export type GoalTrader = keyof typeof goalTraders;

export function isGoalTrader(id: unknown): id is GoalTrader {
  return id === "branden" || id === "cam";
}

export const quarterNumbers = [1, 2, 3, 4] as const;
export const goalScores = [
  "No progress",
  "Started",
  "Partially met",
  "Nearly met",
  "Met"
] as const;

export type Idea = { title: string; notes: string; owner?: GoalTrader };
export type Goal = {
  title: string;
  description: string;
  measure: string;
  habits?: string;
  completed?: boolean;
  owner: GoalTrader;
  due: string;
  milestones: string[];
};
export const progressStatuses = {
  todo: "To do",
  "on-track": "On track",
  "needs-attention": "Needs attention",
  blocked: "Blocked",
  complete: "Complete"
} as const;
export type ProgressStatus = keyof typeof progressStatuses;

export function isProgressStatus(value: unknown): value is ProgressStatus {
  return typeof value === "string" && Object.hasOwn(progressStatuses, value);
}

export function isMilestonePercent(value: unknown): value is number {
  return typeof value === "number" && Number.isInteger(value) && value >= 0 && value <= 100;
}

export type Progress = {
  date: string;
  status?: ProgressStatus;
  milestone?: string;
  milestoneProgress?: { target: string; percent: number };
  cardPercent?: number;
  boardMove?: true;
  result: string;
  notes: string;
  nextStep: string;
};
export type Review = { quarter: string; score: number; evidence: string; nextFocus: string; milestone?: string };
export type MilestoneCard = { title: string; description: string; owner: GoalTrader; quarter: string };

export function calendarQuarter(date: string) {
  return Math.ceil(Number(date.slice(5, 7)) / 3);
}

export function quarterKey(date: string) {
  return `${date.slice(0, 4)}-Q${calendarQuarter(date)}`;
}

export function goalMilestone(goal: Goal, year: string, quarter: number) {
  return goal.due.slice(0, 4) === year ? goal.milestones[quarter - 1] || "" : "";
}

type EntryData =
  | { kind: "idea"; data: Idea }
  | { kind: "goal"; data: Goal }
  | { kind: "card"; data: MilestoneCard }
  | { kind: "progress"; data: Progress }
  | { kind: "review"; data: Review };

export type GoalEntry = EntryData & {
  id: string;
  parentId: string | null;
  author: GoalTrader;
  createdAt: string;
  revision: number;
};
export type SavedGoal = Extract<GoalEntry, { kind: "goal" }>;
export type SavedProgress = Extract<GoalEntry, { kind: "progress" }>;
export type SavedCard = Extract<GoalEntry, { kind: "card" }>;
