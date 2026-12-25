/**
 * The hint read aloud by the PC's own voice (lib/sweepVoice says which and when), or a soft tone without one; with a
 * mute that is remembered. Nothing leaves the PC: a voice the browser would fetch from the internet is never used.
 */
import { useEffect, useRef, useState } from "react";
import { playDoneSound, playHintTone, unlockAudio } from "../../../lib/sound";
import { sweepOf } from "../../../lib/sweep";
import { cueOf, freshVoice, pickVoice, voiceStep } from "../../../lib/sweepVoice";
import { storage } from "../../../lib/util";
import { useCalib } from "../../../store/calib";

const KEY = "ohs.sweepVoice";
const synth = (): SpeechSynthesis | null => (typeof window !== "undefined" && "speechSynthesis" in window ? window.speechSynthesis : null);

export type HintVoice = { on: boolean; setOn: (on: boolean) => void; /** The PC has a voice of its own that reads English. */ hasVoice: boolean };

export function useHintVoice(): HintVoice {
  const [on, setOnState] = useState<boolean>(() => storage.get<boolean>(KEY, true));
  const [voice, setVoice] = useState<SpeechSynthesisVoice | null>(null);
  const mem = useRef(freshVoice());
  const now = useRef({ on, voice });
  now.current = { on, voice };

  // the list of voices may come a moment after the page
  useEffect(() => {
    const s = synth();
    if (!s) return;
    const read = () => setVoice(pickVoice(s.getVoices()));
    read();
    s.addEventListener?.("voiceschanged", read);
    return () => s.removeEventListener?.("voiceschanged", read);
  }, []);

  useEffect(() => {
    let timer: ReturnType<typeof setTimeout> | null = null;
    const hush = () => {
      if (timer) clearTimeout(timer);
      timer = null;
      synth()?.cancel();
    };
    const step = () => {
      const { session, live } = useCalib.getState();
      const { on: sound, voice: v } = now.current;
      const todo = voiceStep(mem.current, cueOf(session, sweepOf(live)?.hint), performance.now());
      if (!sound) return;
      if (todo.stop) hush();
      if (todo.sound === "done") playDoneSound();
      else if (todo.sound === "hint" && !v) playHintTone();
      if (todo.say && v) {
        const u = new SpeechSynthesisUtterance(todo.say);
        u.voice = v;
        u.lang = v.lang;
        timer = setTimeout(() => synth()?.speak(u), 60); // spoken right after a cancel, some browsers drop it
      }
    };
    step();
    const off = useCalib.subscribe((s, p) => {
      if (s.live !== p.live || s.session !== p.session) step();
    });
    return () => {
      off();
      hush();
    };
  }, []);

  return {
    on,
    hasVoice: voice !== null,
    setOn: (v) => {
      storage.set(KEY, v);
      setOnState(v);
      mem.current = freshVoice(); // switched on: the hint there now is said
      if (v) unlockAudio();
      else synth()?.cancel();
    },
  };
}
