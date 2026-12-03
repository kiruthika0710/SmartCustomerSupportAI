import os
from datetime import datetime
import pandas as pd
import streamlit as st

from api_client import APIClient, APIError

st.set_page_config(
    page_title="Smart Customer Support AI",
    page_icon="??",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .block-container {padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1440px;}
    [data-testid="stSidebar"] {border-right: 1px solid rgba(128,128,128,.2);}
    .hero {padding: 1.25rem 1.5rem; border-radius: 14px;
           background: linear-gradient(115deg, #132b46, #245b78);
           color: white; margin-bottom: 1rem;}
    .hero h1 {color:white; margin:0 0 .25rem 0; font-size:1.8rem;}
    .hero p {color:#e4edf5; margin:0;}
    .muted {color: #778399; font-size: .9rem;}
    div[data-testid="stMetric"] {background: rgba(128,128,128,.07);
        border: 1px solid rgba(128,128,128,.15); padding: 12px; border-radius: 10px;}
    .small-note {font-size:.85rem; color:#7b8494;}
</style>
""", unsafe_allow_html=True)

def hero(title, subtitle):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)

def display_error(err):
    st.error(str(err))

def safe_text(value, fallback="Not available"):
    if value is None or value == "":
        return fallback
    return str(value)

# Sidebar configuration: API key stays in this local Streamlit session.
with st.sidebar:
    st.markdown("## Support AI")
    st.caption("Ticket Prioritization | SLA Risk | Team Routing")
    page = st.radio(
        "NAVIGATION",
        ["Dashboard", "Ticket Analysis", "Prediction History", "System Monitoring"],
        label_visibility="visible",
    )
    st.divider()
    st.markdown("### Backend connection")

    # Read Streamlit Cloud secrets when configured; otherwise use local environment variables.
    try:
        default_api_url = st.secrets.get(
            "API_BASE_URL",
            os.getenv("API_BASE_URL", "http://localhost:8001")
        )
        default_api_key = st.secrets.get(
            "API_KEY",
            os.getenv("API_KEY", "")
        )
    except Exception:
        default_api_url = os.getenv("API_BASE_URL", "http://localhost:8001")
        default_api_key = os.getenv("API_KEY", "")

    api_url = st.text_input(
        "API base URL",
        value=default_api_url,
        help="Backend API address"
    )

    api_key = st.text_input(
        "X-API-Key",
        type="password",
        value=default_api_key,
        key="admin_api_key_input_v2",
        help="Enter your backend API key. It is not displayed or saved by this app."
    )

    st.caption("Use an ADMIN or SUPPORT_AGENT key for all prediction features.")
    connected_client = APIClient(api_url, api_key) if api_url.strip() and api_key else None
    if connected_client:
        st.success("API key entered")
    else:
        st.warning("Enter your API key to connect")

client = connected_client

if page == "Dashboard":
    hero("Smart Customer Support AI", "Intelligent ticket analysis for faster and more organized customer support.")
    st.markdown("### System overview")
    if not client:
        st.info("Enter your backend API key in the sidebar to load live system information.")
    else:
        c1, c2, c3 = st.columns(3)
        try:
            health = client.ready()
            ready = health.get("ready", health.get("status") == "ready")
            c1.metric("Backend status", "Ready" if ready else "Check required")
            c2.metric("Service", safe_text(health.get("status"), "Running"))
            c3.metric("ML model", "Loaded" if health.get("model_loaded", health.get("ml_model_loaded", False)) else "See diagnostics")
            with st.expander("Readiness response"):
                st.json(health)
        except APIError as e:
            c1.metric("Backend status", "Unavailable")
            display_error(e)
        try:
            stats = client.statistics()
            st.markdown("### Prediction statistics")
            if isinstance(stats, dict) and stats:
                cols = st.columns(min(4, max(1, len(stats))))
                for col, (key, value) in zip(cols, list(stats.items())[:4]):
                    col.metric(key.replace("_", " ").title(), str(value))
                with st.expander("Full statistics response"):
                    st.json(stats)
            else:
                st.caption("No statistics were returned.")
        except APIError as e:
            st.caption(f"Statistics are not currently available: {e}")
    st.markdown("### What this application does")
    a, b, c = st.columns(3)
    a.markdown("**1. Priority prediction**\n\nEstimates the priority of an incoming support ticket using the registered ML model.")
    b.markdown("**2. SLA risk assessment**\n\nAssesses the likelihood of a ticket breaching its service-level target.")
    c.markdown("**3. Team recommendation**\n\nSuggests a support team and an alternative team for handling the ticket.")
    st.info("SLA risk assessment and team routing use the backend's rule-based logic; priority prediction uses the registered machine-learning model.")

elif page == "Ticket Analysis":
    hero("Ticket Analysis", "Submit a customer issue and receive an integrated prediction from the FastAPI backend.")
    if not client:
        st.warning("Enter your API key in the sidebar before submitting a ticket.")
    else:
        with st.form("ticket_analysis_form"):
            st.markdown("#### Ticket details")
            ticket_id = st.text_input("Ticket ID (optional)", placeholder="e.g. TICKET-1001")
            ticket_text = st.text_area(
                "Customer issue *",
                height=150,
                max_chars=10000,
                placeholder="Describe the customer's issue in detail (minimum 5 characters)...",
            )
            left, right = st.columns(2)
            with left:
                customer_type = st.selectbox("Customer type", ["Regular", "Premium", "VIP", "Enterprise"])
                channel = st.selectbox("Communication channel", ["Email", "Chat", "Phone", "Web", "Social Media"])
                sla_target = st.number_input("SLA target (hours)", min_value=0.1, value=24.0, step=1.0)
                elapsed = st.number_input("Elapsed hours", min_value=0.0, value=0.0, step=0.5)
            with right:
                paused = st.number_input("Paused hours", min_value=0.0, value=0.0, step=0.5)
                workload = st.slider("Team workload (%)", min_value=0.0, max_value=100.0, value=50.0)
                reopen = st.number_input("Reopen count", min_value=0, value=0, step=1)
                complexity = st.slider("Issue complexity (0â€“10)", min_value=0.0, max_value=10.0, value=5.0, step=0.5)
            existing_priority = st.selectbox("Existing priority (if known)", ["Not provided", "Low", "Medium", "High", "Highest", "Blocker"])
            submitted = st.form_submit_button("Analyze ticket", type="primary", use_container_width=True)

        if submitted:
            if len(ticket_text.strip()) < 5:
                st.error("Please enter at least 5 characters in the customer issue.")
            elif len(ticket_text) > 10000:
                st.error("Ticket description must not exceed 10,000 characters.")
            else:
                payload = {
                    "ticket_id": ticket_id.strip() or None,
                    "ticket_text": ticket_text.strip(),
                    "customer_type": customer_type,
                    "channel": channel,
                    "priority": None if existing_priority == "Not provided" else existing_priority,
                    "sla_target_hours": float(sla_target),
                    "elapsed_hours": float(elapsed),
                    "paused_hours": float(paused),
                    "team_workload": float(workload),
                    "reopen_count": int(reopen),
                    "issue_complexity_score": float(complexity),
                }
                with st.spinner("Analyzing ticket with the backend prediction engine..."):
                    try:
                        result = client.analyze(payload)
                        st.session_state["last_prediction"] = result
                        st.session_state["last_ticket_text"] = ticket_text
                    except APIError as e:
                        display_error(e)

        result = st.session_state.get("last_prediction")
        if result:
            st.divider()
            st.markdown("### Analysis result")
            r1, r2, r3 = st.columns(3)
            r1.metric("Predicted priority", safe_text(result.get("predicted_priority")))
            r2.metric("SLA risk", safe_text(result.get("sla_risk_level")), f'{result.get("sla_risk_score", 0):.1f} / 100')
            r3.metric("Recommended team", safe_text(result.get("recommended_team")))
            d1, d2 = st.columns(2)
            d1.metric("Priority confidence", f'{result.get("priority_confidence", 0) * 100:.1f}%')
            d2.metric("Routing confidence", f'{result.get("routing_confidence", 0) * 100:.1f}%')
            st.markdown("#### Priority probability distribution")
            probabilities = result.get("priority_probabilities") or {}
            if probabilities:
                probability_df = pd.DataFrame(
                    [{"Priority": k, "Probability": float(v)} for k, v in probabilities.items()]
                ).sort_values("Probability", ascending=False)
                st.bar_chart(probability_df.set_index("Priority"))
            else:
                st.caption("Probability distribution was not included in this response.")
            x, y = st.columns(2)
            x.markdown("**Alternative team**")
            x.write(safe_text(result.get("alternative_team")))
            y.markdown("**Model version**")
            y.write(safe_text(result.get("priority_model_version")))
            st.markdown("#### Explanation")
            st.write(safe_text(result.get("explanation")))
            st.caption(
                f"Ticket: {safe_text(result.get('ticket_id'))}  |  "
                f"Prediction source: {safe_text(result.get('priority_prediction_source'))}  |  "
                f"Method: {safe_text(result.get('method'))}"
            )
            st.caption(f"Timestamp: {safe_text(result.get('timestamp'))}")
            with st.expander("View complete API response"):
                st.json(result)

elif page == "Prediction History":
    hero("Prediction History", "Review previously saved prediction records from the backend database.")
    if not client:
        st.warning("Enter your API key in the sidebar to view history.")
    else:
        f1, f2, f3 = st.columns([1, 1, 2])
        page_no = f1.number_input("Page", min_value=1, value=1, step=1)
        page_size = f2.selectbox("Records per page", [10, 20, 50, 100], index=1)
        ticket_filter = f3.text_input("Filter by ticket ID (optional)")
        if st.button("Load history", type="primary"):
            try:
                history = client.history(
                    page=int(page_no),
                    page_size=int(page_size),
                    ticket_id=ticket_filter.strip() or None,
                )
                st.session_state["history_result"] = history
            except APIError as e:
                display_error(e)
        history = st.session_state.get("history_result")
        if history:
            st.caption(
                f"Total records: {history.get('total_records', 0)}  |  "
                f"Page {history.get('page', 1)} of {history.get('total_pages', 1)}"
            )
            records = history.get("records", [])
            if records:
                st.dataframe(pd.json_normalize(records), use_container_width=True, hide_index=True)
                with st.expander("View raw history response"):
                    st.json(history)
            else:
                st.info("No prediction records found for this query.")
        else:
            st.info("Select your filters and click **Load history**.")

elif page == "System Monitoring":
    hero("System Monitoring", "Inspect backend readiness and available monitoring metrics.")
    if not client:
        st.warning("Enter your API key in the sidebar to view monitoring information.")
    else:
        if st.button("Refresh system status", type="primary"):
            try:
                st.session_state["monitor_health"] = client.ready()
            except APIError as e:
                display_error(e)
            try:
                st.session_state["monitor_metrics"] = client.monitoring()
            except APIError as e:
                st.warning(f"Monitoring metrics could not be loaded: {e}")
        health = st.session_state.get("monitor_health")
        metrics = st.session_state.get("monitor_metrics")
        if health:
            st.markdown("### Backend readiness")
            st.json(health)
        if metrics:
            st.markdown("### Monitoring metrics")
            st.json(metrics)
        if not health and not metrics:
            st.info("Click **Refresh system status** to fetch live backend diagnostics.")

