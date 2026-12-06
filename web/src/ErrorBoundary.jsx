import React from "react";

export default class ErrorBoundary extends React.Component {
  state = { failed: false };

  static getDerivedStateFromError() {
    return { failed: true };
  }

  reset = () => {
    this.props.onReset?.();
    this.setState({ failed: false });
  };

  render() {
    if (!this.state.failed) return this.props.children;
    if (this.props.fallback) return this.props.fallback(this.reset);
    return (
      <div className="experience">
        <main className="experience-content">
          <section className="writing-stage" role="alert">
            <div className="micro-label">INTERFACE RECOVERY</div>
            <h1>Let’s try that again.</h1>
            <p>
              This screen could not be displayed. Your draft is kept in this
              tab, and cases already saved remain in your workspace.
            </p>
            <button className="submit-story" onClick={this.reset}>
              Reopen the interface
            </button>
          </section>
        </main>
      </div>
    );
  }
}
