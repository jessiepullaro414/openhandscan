/** The record-and-move result: the engine's verdict, a row per part, the details folded, and Save or Record again. */
import { CircleCheck, CircleX, Download, FlaskConical, Info, ListChecks, Play, RotateCcw, Save, ScanLine, ThumbsUp, TriangleExclamationPoint, Video, X } from "lucide-react";
import { useState } from "react";
import type { CalibResult } from "../../../api/types";
import { sentence } from "../../../api/http";
import { Badge } from "../../../components/ui/Badge";
import { Button } from "../../../components/ui/Button";
import { ConfirmDialog } from "../../../components/ui/Dialog";
import { Callout, Code, Section } from "../../../components/ui/Layout";
import { resultBadge } from "../../../lib/calibWords";
import { downloadFile, useFetching } from "../../../lib/download";
import { navigate, paths } from "../../../lib/router";
import { GRADE_TONE } from "../../../lib/setup";
import { cardLook, closeAsks, partRows, resultButtons, saveAnywayText, savedTitle, spareText } from "../../../lib/sweepResult";
import { cn } from "../../../lib/util";
import { useCalib } from "../../../store/calib";
import { Disclosure, StepHeader, StepPage } from "../common";
import { MetricRow, SavedNotes, VerdictCard } from "../ResultView";
import { LasersNotice, LasersOff } from "./LasersNotice";

function Parts({ result }: { result: CalibResult }) {
  return (
    <ul className="divide-y divide-line rounded-xl border border-line bg-surface px-4 shadow-sm" aria-label="The parts">
      {partRows(result).map((p) => {
        const tone = GRADE_TONE[p.grade];
        const Icon = p.ok ? CircleCheck : p.grade === "usable" ? ThumbsUp : p.grade === "poor" ? TriangleExclamationPoint : CircleX;
        return (
          <li key={p.part} className="flex items-start gap-3 py-3">
            <Icon size={20} className={cn("mt-px shrink-0", tone === "ok" ? "text-ok" : tone === "warn" ? "text-warn" : "text-danger")} aria-hidden />
            <div className="min-w-0 flex-1">
              <div className="flex flex-wrap items-center gap-2 text-sm font-semibold text-fg">
                {p.name}
                <Badge tone={tone}>{p.word}</Badge>
                {p.worse ? <Badge tone="warn">Worse than the one in use</Badge> : null}
              </div>
              {p.text ? <p className="mt-0.5 text-sm text-muted">{sentence(p.text)}</p> : null}
            </div>
          </li>
        );
      })}
    </ul>
  );
}

function Details({ result: r, missing }: { result: CalibResult; missing: string[] }) {
  const fetching = useFetching();
  return (
    <Disclosure title="Details" icon={ListChecks}>
      <div className="space-y-4 pt-1">
        {missing.length ? (
          <ul className="list-disc space-y-1 pl-5 text-sm text-fg" aria-label="Also missing">
            {missing.map((t) => (
              <li key={t}>{sentence(t)}</li>
            ))}
          </ul>
        ) : null}
        {r.metrics.length ? (
          <ul className="divide-y divide-line">
            {r.metrics.map((m, i) => (
              <MetricRow key={`${m.label}-${i}`} m={m} />
            ))}
          </ul>
        ) : null}
        {r.sim_truth?.length ? (
          <Section title="Against the true calibration" icon={FlaskConical} description="Only the simulator knows the truth">
            <ul className="divide-y divide-line">
              {r.sim_truth.map((m, i) => (
                <MetricRow key={`${m.label}-${i}`} m={m} />
              ))}
            </ul>
          </Section>
        ) : null}
        <Button size="sm" variant="ghost" icon={Download} loading={fetching(r.report_url)} onClick={() => void downloadFile(r.report_url, "calibration_sweep_report.json", "small")}>
          Download full report
        </Button>
      </div>
    </Disclosure>
  );
}

export function SweepResult({ since, onRecord, onAgain }: { since: number | null; onRecord: () => void; onAgain: () => void }) {
  const session = useCalib((s) => s.session)!;
  const action = useCalib((s) => s.action);
  const save = useCalib((s) => s.save);
  const solve = useCalib((s) => s.solve);
  const cancel = useCalib((s) => s.cancel);
  const [ask, setAsk] = useState<"anyway" | "close" | null>(null);
  const r = session.result;
  const saved = session.state === "saved" ? session.saved : null;
  const b = r ? resultButtons(r) : { save: null, anyway: false, recordFirst: true };
  const look = r ? cardLook(r) : { grade: "failed" as const, badge: false };
  const spare = r ? spareText(r) : { compared: null, missing: [] };
  const good = [...(spare.compared ? [spare.compared] : []), ...(saved ? [] : (r?.notes ?? []))];
  const busy = action !== null;

  const saveButton = b.save ? (
    <Button variant={b.recordFirst ? "secondary" : "primary"} size="lg" icon={Save} loading={action === "save"} disabled={busy} onClick={() => void save(false)}>
      {b.save}
    </Button>
  ) : null; // the thing to do stands last

  return (
    <StepPage>
      <StepHeader page="sweep" aside={saved ? null : <LasersOff />} />
      {session.sweep?.say && !saved ? <Callout tone="warn" icon={TriangleExclamationPoint} title={sentence(session.sweep.say)} className="mb-4" /> : null}
      <LasersNotice since={since} className="mb-4" />

      {saved ? (
        <div className="mb-5 rounded-2xl border border-ok/35 bg-ok-soft/60 p-6 shadow-sm" role="status">
          <div className="flex flex-wrap items-center gap-4">
            <CircleCheck size={34} className="shrink-0 text-ok" aria-hidden />
            <div className="min-w-[260px] flex-1">
              <h2 className="font-display text-2xl font-semibold tracking-[-0.01em] text-fg">{savedTitle(saved.parts)}</h2>
              <p className="mt-1 text-sm text-muted">
                In <Code>{saved.path}</Code>
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <Button icon={RotateCcw} disabled={busy} loading={action === "start"} onClick={onAgain}>
                Calibrate again
              </Button>
              <Button variant="primary" size="lg" icon={ScanLine} onClick={() => navigate(paths.scan())}>
                Scan
              </Button>
            </div>
          </div>
          <SavedNotes notes={saved.notes} />
        </div>
      ) : r ? (
        <VerdictCard result={{ ...r, grade: look.grade }} badge={look.badge ? resultBadge(r.grade, r.kind, r.ok, sentence(r.headline)) : null} saved={false} />
      ) : null}

      {r ? (
        <div className="space-y-4">
          <Parts result={r} />
          {good.length ? (
            <ul className="space-y-1.5" aria-label="Good to know">
              {good.map((n, i) => (
                <li key={i} className="flex items-start gap-2 text-sm text-muted">
                  <Info size={15} className="mt-0.5 shrink-0" aria-hidden />
                  <span>{sentence(n)}</span>
                </li>
              ))}
            </ul>
          ) : null}
          <Details result={r} missing={spare.missing} />
        </div>
      ) : null}

      <div className="min-h-6 flex-1" aria-hidden />
      {!saved ? (
        <div className="sticky bottom-0 z-10 -mx-6 flex flex-wrap items-center gap-2 border-t border-line bg-bg/85 px-6 py-3 backdrop-blur xl:-mx-10 xl:px-10">
          <Button variant="ghost" icon={X} loading={action === "cancel"} disabled={busy} onClick={() => (closeAsks(session) ? setAsk("close") : void cancel())}>
            Close
          </Button>
          <div className="flex-1" />
          {b.anyway ? (
            <Button variant="ghost" icon={Save} disabled={busy} onClick={() => setAsk("anyway")}>
              Save anyway
            </Button>
          ) : null}
          {session.sweep?.can_solve ? (
            <Button icon={Play} loading={action === "solve"} disabled={busy} onClick={() => void solve()}>
              Work it out
            </Button>
          ) : null}
          {b.recordFirst ? saveButton : null}
          <Button variant={b.recordFirst ? "primary" : "secondary"} size="lg" icon={Video} loading={action === "sweep_record"} disabled={busy} onClick={onRecord}>
            Record again
          </Button>
          {b.recordFirst ? null : saveButton}
        </div>
      ) : null}

      <ConfirmDialog open={ask === "anyway"} onClose={() => setAsk(null)} title="Save what is not good yet?" confirmLabel="Save anyway" tone="danger" onConfirm={() => save(true)}>
        {r ? saveAnywayText(r) : null} Your calibration file as it is now is kept as a backup.
      </ConfirmDialog>
      <ConfirmDialog open={ask === "close"} onClose={() => setAsk(null)} title="Close without saving?" confirmLabel="Close without saving" tone="danger" onConfirm={() => cancel()}>
        This result can still be saved, and closing gives it up. The calibration you use now does not change.
      </ConfirmDialog>
    </StepPage>
  );
}
