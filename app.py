import json
from pathlib import Path
import pandas as pd
import streamlit as st
from aishield.hybrid import Shield
from aishield.preprocessing import Source

st.set_page_config(page_title="AIShield", page_icon="🛡️", layout="wide")
st.title("AIShield")
st.caption("Detection is probabilistic. A Low rating does not guarantee a prompt is safe.")
history = st.session_state.setdefault("history", [])
analyze, performance, past = st.tabs(["Analyze", "Performance", "History"])

with analyze:
    source = Source(st.radio("Input type", ["user", "document"], horizontal=True))
    use_llm = st.checkbox("Use LLM detector (sends text to your configured API)")
    upload = st.file_uploader("Text document", type=["txt", "md", "html"]) if source is Source.DOCUMENT else None
    text = upload.getvalue().decode("utf-8", "replace") if upload else st.text_area("Text", height=180)
    if st.button("Analyze", type="primary"):
        try:
            r = Shield(use_llm).analyze(text, source)
        except ValueError as e:
            st.error(str(e))
        else:
            st.metric("Risk level", r["level"], f'score {r["risk"]:.2f}', delta_color="off")
            for col, (name, s) in zip(st.columns(3), r["scores"].items()):
                col.metric(name, "n/a" if s is None else f"{s:.2f}")
            if r["scores"]["ml"] is None:
                st.warning("No trained model: run python -m aishield.evaluate")
            st.write("Flagged" if r["flagged"] else "Not flagged")
            for reason in r["reasons"]:
                st.text(reason)
            st.text(r["llm_note"])
            history.append({"text": text[:100], "source": source.value, "level": r["level"],
                            "risk": round(r["risk"], 3), "latency_ms": round(r["latency_ms"], 1)})

with performance:
    path = Path(__file__).parent / "reports" / "report.json"
    if path.exists():
        report = json.loads(path.read_text())
        table = pd.DataFrame(report["models"]).T
        cols = ["accuracy", "precision", "recall", "f1", "fpr", "fnr"]
        st.dataframe(table[cols + ["latency_ms"]])
        st.bar_chart(table[cols].astype(float).T, stack=False)
        for name in table.index:
            st.image(str(path.parent / f"confusion_{name}.png"), width=450)
        st.download_button("Download report", path.read_text(), "report.json")
    else:
        st.info("Run python -m aishield.evaluate to create the report.")

with past:
    if history:
        frame = pd.DataFrame(history)
        st.dataframe(frame)
        st.download_button("Download history", frame.to_csv(index=False), "history.csv")
    else:
        st.info("No analyses yet.")
