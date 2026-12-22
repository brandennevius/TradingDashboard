import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
import {createRequire} from 'node:module';
import test from 'node:test';
const require = createRequire(import.meta.url);
const parser = require('../public/cam-journal/broker-csv-parser.js');
const source = fs.readFileSync(new URL('../public/cam-journal/app.js', import.meta.url), 'utf8');
const html = fs.readFileSync(new URL('../public/cam-journal/index.html', import.meta.url), 'utf8');
function functionSource(name) {
  const start = source.indexOf(`function ${name}(`);
  assert.ok(start >= 0, `Missing ${name}`);
  let depth = 0;
  for (let i = source.indexOf('{', start); i < source.length; i++) {
    if (source[i] === '{') depth++;
    if (source[i] === '}') depth--;
    if (depth === 0) return source.slice(start, i + 1);
  }
  throw new Error(`Unclosed ${name}`);
}
function harness() {
  const inputs = new Map();
  const context = vm.createContext({
    setups: [], trades: [], crypto: {randomUUID: () => 'test-id'},
    document: {querySelectorAll: () => []},
    $: id => { if (!inputs.has(id)) inputs.set(id, {value: ''}); return inputs.get(id); }
  });
  ['average', 'hasDefinedR', 'getRMultiple', 'validRValue', 'getWinLoss', 'deepClone', 'getSetupByName',
    'analyticsNumber', 'analyticsSummary', 'analyticsFieldsForTrade', 'readTradeAnalytics', 'analyticsTradeVersion',
    'analyticsFilteredTrades', 'getReportFilteredTrades', 'getSelectValues', 'valueMatchesAny',
    'reportSetupName', 'portfolioFilterKey', 'tradeDateValue', 'setupSnapshot',
    'applyAnalyticsFieldManagement', 'crossMetric'].forEach(name => vm.runInContext(functionSource(name), context));
  return context;
}
const closed = (pl, risk, analytics) => ({pl, risk, analytics, status: 'Closed'});

test('analytics excludes missing excursions/R and open trades, while retaining real zero values', () => {
  const c = harness();
  const stats = c.analyticsSummary([
    closed(200, 100, {mfe: 2, mae: -1, directionConfirmed: 'yes', setupOutcome: 'Worked - Captured'}),
    closed(-50, '', {mfe: '', mae: null, directionConfirmed: 'no', setupOutcome: 'Failed - Managed'}),
    closed(0, 100, {mfe: 0, mae: 0}),
    {pl: 999, risk: 1, status: 'Open', analytics: {mfe: 999, mae: -999, directionConfirmed: 'yes'}}
  ]);
  assert.equal(stats.trades, 4);
  assert.equal(stats.closed, 3);
  assert.equal(stats.wins, 1);
  assert.equal(stats.rCount, 2);
  assert.equal(stats.avgWinningR, 2);
  assert.equal(stats.avgLosingR, null);
  assert.equal(stats.winLossRatio, null);
  assert.equal(stats.totalR, 2);
  assert.equal(stats.avgMfe, 1);
  assert.equal(stats.avgMae, -0.5);
  assert.equal('directionReviewed' in stats, false);
  assert.equal('outcomeReviewed' in stats, false);
});

test('analytics with no measurements shows missing values rather than zero', () => {
  const c = harness();
  const s = c.analyticsSummary([closed(10, '', {mfe: '', mae: '  '})]);
  assert.equal(s.avgWinningR, null);
  assert.equal(s.avgLosingR, null);
  assert.equal(s.winLossRatio, null);
  assert.equal(s.avgMfe, null);
  assert.equal(s.avgMae, null);
});

test('historical empty field snapshots do not inherit later questions', () => {
  const c = harness();
  c.setups = [{id: 's', name: 'BBC', currentVersion: 2, analyticsFields: [{id: 'new'}], versions: [{version: 1}, {version: 2, analyticsFields: [{id: 'new'}]}]}];
  assert.equal(c.analyticsFieldsForTrade({setup: 'BBC', analytics: {fieldsSnapshot: []}}).length, 0);
  assert.equal(c.analyticsFieldsForTrade({setup: 'BBC', setupScore: {setupVersion: 1}}).length, 0);
  assert.equal(c.analyticsFieldsForTrade({setup: 'BBC'})[0].id, 'new');
});

test('saved analytics fields and versions remain frozen after the setup is edited', () => {
  const c = harness();
  c.setups = [{id: 's', name: 'BBC', currentVersion: 2, versions: [{version: 1, analyticsFields: [{id: 'v1'}]}, {version: 2, analyticsFields: [{id: 'v2'}]}]}];
  const t = {setup: 'BBC', analytics: {setupVersion: 1, fieldsSnapshot: [{id: 'old', label: 'Original'}]}};
  c.$('editSetup').value = 'BBC';
  const saved = c.readTradeAnalytics(t);
  assert.equal(saved.setupVersion, 1);
  assert.equal(saved.fieldsSnapshot[0].id, 'old');
  assert.equal(saved.mfe, '');
  assert.equal(c.analyticsFieldsForTrade({setup: 'BBC', analytics: {setupVersion: 1}})[0].id, 'v1');
});

test('saving a review removes the retired hard-coded analytics fields', () => {
  const c = harness();
  c.setups = [{id: 's', name: 'BBC', currentVersion: 1, analyticsFields: []}];
  c.$('editSetup').value = 'BBC';
  const saved = c.readTradeAnalytics({
    setup: 'BBC',
    analytics: {
      directionConfirmed: 'yes',
      setupOutcome: 'Worked - Captured',
      entryQuality: 'Ideal',
      setupFollowed: 'yes'
    }
  });
  assert.equal(saved.directionConfirmed, undefined);
  assert.equal(saved.setupOutcome, undefined);
  assert.equal(saved.entryQuality, undefined);
  assert.equal(saved.setupFollowed, undefined);
});

test('switching setups saves the destination fields and version', () => {
  const c = harness();
  c.setups = [{id: 'dest', name: 'New Setup', currentVersion: 3, versions: [{version: 3, analyticsFields: [{id: 'dest-field'}]}]}];
  c.$('editSetup').value = 'New Setup';
  const saved = c.readTradeAnalytics({setup: 'BBC', setupScore: {setupVersion: 1}, analytics: {setupVersion: 1, fieldsSnapshot: [{id: 'old'}]}});
  assert.equal(saved.setupVersion, 3);
  assert.equal(saved.fieldsSnapshot[0].id, 'dest-field');
});

test('CSV reconciliation retains analytics alongside screenshots and grading', () => {
  const analytics = {mfe: 2, mae: -1, fieldsSnapshot: [{id: 'field'}], custom: {field: 'yes'}, setupVersion: 2};
  const saved = parser.preserveManualFields({id: 'manual', analytics, setupScore: {grade: 'A'}, screenshots: [{url: '/shot'}]}, {id: 'import', pl: 20});
  assert.deepEqual(saved.analytics, analytics);
  assert.equal(saved.setupScore.grade, 'A');
  assert.equal(saved.screenshots[0].url, '/shot');
  assert.equal(saved.pl, 20);
});

test('CSV reconciliation retains the manual risk-distance reference', () => {
  const saved = parser.preserveManualFields({id: 'manual', riskDistance: '1.375'}, {id: 'import', riskDistance: ''});
  assert.equal(saved.riskDistance, '1.375');
});

test('setup snapshots deep-copy analytics without altering grading criteria', () => {
  const c = harness();
  const setup = {criteria: {stf: [{text: 'Original', max: 2}]}, gradeRules: [], analyticsFields: [{id: 'f', label: 'Original'}]};
  const snapshot = c.setupSnapshot(setup, 2);
  setup.analyticsFields[0].label = 'Changed';
  assert.equal(snapshot.analyticsFields[0].label, 'Original');
  assert.equal(snapshot.criteria.stf[0].text, 'Original');
});

test('answer replacement updates current setup, versions, snapshots, and historical trade answers', () => {
  const c = harness();
  const field = {id: 'channel', label: 'Channel', type: 'dropdown', options: ['Wide', 'Tight']};
  const setup = {id: 's', name: 'BBC', currentVersion: 2, analyticsFields: [structuredClone(field)], versions: [
    {version: 1, analyticsFields: [structuredClone(field)]},
    {version: 2, analyticsFields: [structuredClone(field)]}
  ]};
  const linked = [{setupId: 's', analytics: {custom: {channel: 'Wide'}, fieldsSnapshot: [structuredClone(field)]}}];
  c.setups = [setup];
  c.applyAnalyticsFieldManagement(setup, linked, 'channel', 'merge', 'Wide', 'Tight', 'all');
  assert.deepEqual(Array.from(setup.analyticsFields[0].options), ['Tight']);
  assert.deepEqual(Array.from(setup.versions[0].analyticsFields[0].options), ['Tight']);
  assert.deepEqual(Array.from(linked[0].analytics.fieldsSnapshot[0].options), ['Tight']);
  assert.equal(linked[0].analytics.custom.channel, 'Tight');
});

test('going-forward field rename freezes historical questions before editing current setup', () => {
  const c = harness();
  const oldField = {id: 'channel', label: 'Channel Type', type: 'text', options: []};
  const setup = {id: 's', name: 'BBC', currentVersion: 2, analyticsFields: [structuredClone(oldField)], versions: [{version: 2, analyticsFields: [structuredClone(oldField)]}]};
  const linked = [{setupId: 's', setup: 'BBC', analytics: {custom: {channel: 'Rising'}, setupVersion: 2}}];
  c.setups = [setup];
  c.applyAnalyticsFieldManagement(setup, linked, 'channel', 'field', '', 'Channel Quality', 'future');
  assert.equal(setup.analyticsFields[0].label, 'Channel Quality');
  assert.equal(setup.versions[0].analyticsFields[0].label, 'Channel Quality');
  assert.equal(linked[0].analytics.fieldsSnapshot[0].label, 'Channel Type');
});

test('tag normalization accepts object labels and recovers names when corrupt values exist', () => {
  const context = vm.createContext({
    trades: [{secondaryTag: {label: 'Gap Fill'}, mistakeTag: 'Chased'}],
    tags: {secondary: [{id: 'news', label: 'News'}, '[object Object]'], mistakes: [{id: 'm1', name: 'Late'}]},
    stableId: type => `${type}-id`
  });
  ['tagRecord', 'normalizeTagList', 'normalizeTags'].forEach(name => vm.runInContext(functionSource(name), context));
  context.normalizeTags();
  assert.deepEqual(Array.from(context.tags.secondary, item => item.name), ['Gap Fill', 'News']);
  assert.equal(context.trades[0].secondaryTag, 'Gap Fill');
  assert.deepEqual(Array.from(context.tags.mistakes, item => item.name), ['Late']);
});

test('cross-comparison metrics exclude open trades from performance values', () => {
  const c = harness();
  const list = [closed(200, 100, {mfe: 3, mae: -1}), closed(-100, 100, {mfe: 1, mae: -1}), {status: 'Open', pl: 5000, risk: 1, analytics: {mfe: 50}}];
  assert.equal(c.crossMetric(list, 0), 100);
  assert.equal(c.crossMetric(list, 1), 1);
  assert.equal(c.crossMetric(list, 2), 50);
  assert.equal(c.crossMetric(list, 3), 0.5);
});

test('analytics filters distinguish frozen review versions and direction', () => {
  const c = harness();
  c.trades = [{setup: 'BBC', direction: 'Long', grade: 'A', analytics: {setupVersion: 1}}, {setup: 'BBC', direction: 'Short', grade: 'A', analytics: {setupVersion: 2}}];
  c.$('reportSetup').value = 'BBC'; c.$('analyticsVersion').value = '2'; c.$('reportDirection').value = 'Short';
  assert.equal(c.analyticsFilteredTrades().length, 1);
  c.$('reportGrade').value = 'B';
  assert.equal(c.analyticsFilteredTrades().length, 0);
});

test('Version 79 UI uses custom analytics questions and shared Data Health filters', () => {
  assert.doesNotMatch(html, /id="edit(?:DirectionConfirmed|SetupOutcome|EntryQuality|SetupFollowed)"/);
  assert.match(html, /id="editRiskDistance"/);
  assert.match(source, /class="analyticsDragHandle"/);
  assert.match(functionSource('renderDataHealth'), /getReportFilteredTrades\(\)/);
});

test('Version 83 UI exposes setup answer management, cross-comparison, and Playbook result sorting', () => {
  assert.match(source, /class="manageAnalyticsField"/);
  assert.match(html, /id="crossTable"/);
  assert.match(html, /id="playbookResult"/);
  assert.match(html, /id="playbookSort"/);
  assert.match(functionSource('renderPlaybook'), /crossPlaybookIds/);
});

function tradeDialogHarness(trade) {
  const inputs = new Map();
  const context = vm.createContext({
    trades: [trade],
    loadingTradeDialog: false,
    tradeDialogOriginalTrade: null,
    tradeDialogSaved: false,
    tradeDialogDeleted: false,
    CamTradeExcursion: require('../public/cam-journal/trade-excursion-calculator.js'),
    syntheticExecutionsFromTrade: parser.syntheticExecutionsFromTrade,
    dedupeExecutions: parser.dedupeExecutions,
    setTimeout: callback => callback(),
    formatDisplayDate: value => value,
    formatDisplayTime: value => value,
    money: String,
    getRMultiple: () => null,
    cleanBrokerImportNoteText: value => value,
    renderTradeCustomAnalytics: () => {},
    updateAtrStats: () => {},
    renderScreenshotGallery: () => {},
    renderExecutionTable: () => {},
    $: id => {
      if (!inputs.has(id)) inputs.set(id, {
        value: '', textContent: '', dataset: {}, open: false,
        showModal() { this.open = true; }
      });
      return inputs.get(id);
    }
  });
  [
    'numberOrBlank', 'price4', 'analyticsNumber', 'firstEntryFillStats',
    'riskReferenceInfo', 'updateRiskReferencePreview', 'excursionTradeInputs',
    'excursionRFromPrice', 'excursionPriceFromR', 'loadExcursionPriceInput',
    'loadExcursionPriceInputs', 'updateExcursionPreview', 'updateExcursionRPreview',
    'openTradeDialog'
  ].forEach(name => vm.runInContext(functionSource(name), context));
  return context;
}

test('trade dialog opens for legacy, saved-risk-distance, and missing-risk trades', () => {
  for (const overrides of [
    { risk: 20, analytics: { mfe: 2, mae: -1 } },
    { risk: 20, riskDistance: 2, analytics: { mfePrice: 104, maePrice: 98 } },
    { risk: '', size: '', entry: '', analytics: { mfe: 2, mae: -1 } }
  ]) {
    const trade = { id: 'click-regression', ticker: 'TEST', entry: 100, size: 10, direction: 'Long', ...overrides };
    const before = JSON.stringify(trade);
    const context = tradeDialogHarness(trade);
    context.openTradeDialog(trade.id);
    assert.equal(context.$('tradeDialog').open, true);
    assert.equal(context.$('editId').value, trade.id);
    assert.equal(context.loadingTradeDialog, false);
    assert.equal(JSON.stringify(trade), before, 'Opening the dialog must not mutate the saved trade');
    if (trade.risk) {
      assert.equal(context.$('editRiskDistance').value, overrides.riskDistance || '');
      assert.equal(context.$('editMfePrice').value, '104.0000');
      assert.equal(context.$('editMaePrice').value, '98.0000');
      assert.equal(context.$('editMfeCalculated').textContent, 'Calculated MFE: +2.00R');
      assert.equal(context.$('editMaeCalculated').textContent, 'Calculated MAE: -1.00R');
    } else {
      assert.equal(context.$('editMfeCalculated').textContent, 'Saved MFE: +2.00R');
      assert.equal(context.$('editMaeCalculated').textContent, 'Saved MAE: -1.00R');
    }
  }
});
