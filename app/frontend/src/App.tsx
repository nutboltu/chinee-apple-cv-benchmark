import { useCallback, useEffect, useState } from "react";
import * as api from "./api";
import About from "./components/About";
import Results from "./components/Results";
import UploadPanel, { type Settings } from "./components/UploadPanel";

export default function App() {
  const [me, setMe] = useState<api.Me | null>(null);
  const [models, setModels] = useState<api.ModelsResponse | null>(null);
  const [key, setKeyState] = useState(api.getKey());
  const [needsKey, setNeedsKey] = useState(false);
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState({ text: "", error: false });
  const [result, setResult] = useState<api.Detection | null>(null);

  const load = useCallback(async () => {
    try {
      await api.waitUntilReady((s) => setStatus({ text: `Starting the detection service… ${s} s`, error: false }));
      setMe(await api.me());
      setModels(await api.models());
      setNeedsKey(false);
      setStatus({ text: "", error: false });
    } catch (e) {
      const err = e as api.ApiError;
      if (err.status === 401) {
        setNeedsKey(true);
        setStatus({ text: "Enter the access key to use the detector.", error: true });
      } else if (err.status === 403) {
        setStatus({ text: "Your account is not on the list of people allowed to use this app.", error: true });
      } else {
        setStatus({ text: err.message, error: true });
      }
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  // Check a typed key once typing pauses, not on every keystroke.
  const onKey = (k: string) => {
    setKeyState(k);
    api.setKey(k);
  };
  useEffect(() => {
    if (!needsKey || !key) return;
    const t = setTimeout(() => void load(), 500);
    return () => clearTimeout(t);
  }, [key, needsKey, load]);

  const onDetect = async (file: File, s: Settings) => {
    setBusy(true);
    const t0 = Date.now();
    try {
      // A scaled-to-zero GPU may have gone back to sleep since the page loaded.
      await api.waitUntilReady((secs) => setStatus({ text: `Waking up the GPU… ${secs} s`, error: false }));
      const tick = setInterval(
        () => setStatus({ text: `Detecting… ${Math.round((Date.now() - t0) / 1000)} s`, error: false }),
        1000,
      );
      try {
        setResult(await api.detect(file, s.season, s.threshold, s.minSize));
      } finally {
        clearInterval(tick);
      }
      setStatus({ text: "", error: false });
    } catch (e) {
      setStatus({ text: (e as Error).message, error: true });
    } finally {
      setBusy(false);
    }
  };

  return (
    <>
      <header>
        <div className="title">
          <h1>Chinee apple detection from drone imagery</h1>
          {me?.email && (
            <span className="user">
              Signed in as {me.email}
              {me.auth === "easyauth" && (
                <>
                  {" · "}
                  <a href="/.auth/logout">Sign out</a>
                </>
              )}
            </span>
          )}
        </div>
        <p>
          Upload a 1024&nbsp;px tile or a whole drone photo. The model marks every chinee apple plant it finds and
          numbers them, largest first.
        </p>
      </header>
      <main>
        <UploadPanel
          models={models}
          busy={busy}
          status={status}
          needsKey={needsKey}
          keyValue={key}
          onKey={onKey}
          onDetect={onDetect}
        />
        {result ? <Results d={result} /> : <section className="panel placeholder">Results appear here.</section>}
      </main>
      <About models={models} />
    </>
  );
}
