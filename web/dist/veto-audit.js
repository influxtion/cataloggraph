import {auditChallenges} from './audit-challenges-v3.js';

// A supporting answer vetoes the proposed cut. Distinct questions still do not
// guarantee independent reviewer errors; the fallback is explicitly direct.
export function vetoPlan(records, decisions, bridge, rule) {
  if (!['veto3', 'strict2', 'strict3', 'strict4'].includes(rule)) throw Error('Unknown veto rule');
  const proposed = auditChallenges(records, decisions, bridge);
  const alternatives = proposed.filter(q => q.key !== bridge.key);
  const distinct = new Set(alternatives.map(q => q.content)).size;
  if (rule === 'veto3') return proposed;
  const needed = rule === 'strict2' ? 2 : 3;
  if (distinct < needed) return [bridge, bridge, bridge];
  const questions = alternatives.slice(0, needed);
  return rule === 'strict4' ? [...questions, bridge] : questions;
}

export function vetoStatus(answers, required) {
  if (![2,3,4].includes(required) || answers.length > required || answers.some(a => typeof a !== 'boolean')) throw Error('Invalid audit answers');
  if (answers.some(Boolean)) return 'keep';
  return answers.length === required ? 'split' : 'pending';
}
