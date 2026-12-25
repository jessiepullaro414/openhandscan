/**
 * The word on the lasers: the control board's, as the session has it (`lasers_off`), else what the engine last said at the
 * end of a recording or of the step. This screen never says by itself that they are off.
 */
import { Check, TriangleExclamationPoint } from "lucide-react";
import { sentence } from "../../../api/http";
import { Callout } from "../../../components/ui/Layout";
import { endingNotice } from "../../../lib/focusStop";
import { lasersWord } from "../../../lib/sweep";
import { cn } from "../../../lib/util";
import { useCalib } from "../../../store/calib";
import { useConnection } from "../../../store/connection";

/** Small, beside the state: the control board confirmed that every laser is off. */
export function LasersOff({ className }: { className?: string }) {
  const off = useCalib((s) => lasersWord(s.session) === "off");
  return off ? (
    <span className={cn("flex items-center gap-1 text-xs text-muted", className)}>
      <Check size={13} className="shrink-0 text-ok" aria-hidden /> The lasers are off.
    </span>
  ) : null;
}

/** `since` (ms): when the step or its last recording began; null: not begun in this window. */
export function LasersNotice({ since, className }: { since: number | null; className?: string }) {
  const logs = useConnection((s) => s.logs);
  const word = useCalib((s) => lasersWord(s.session));
  const notice = since === null ? null : endingNotice(logs, since);
  if (word === "off" || (!notice && word === null)) return null; // off: said beside the state (LasersOff)
  return notice?.confirmed && word === null ? (
    <Callout tone="neutral" icon={Check} title={sentence(notice.text)} className={className} />
  ) : (
    <Callout tone="danger" icon={TriangleExclamationPoint} title="The lasers may still be on" className={className}>
      <span className="text-sm text-fg">{sentence(notice && !notice.confirmed ? notice.text : "Unplug the scanner's USB cable and look at it.")}</span>
    </Callout>
  );
}
