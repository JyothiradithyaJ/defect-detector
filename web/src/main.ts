import "./styles.css";
import { LineSimulatorController } from "./components/LineSimulator";

const simController = new LineSimulatorController();

function render(): void {
  const app = document.querySelector<HTMLElement>("#app");
  if (!app) return;
  const theme = document.documentElement.getAttribute("data-theme") || "dark";

  app.innerHTML = `
    <div class="app-shell">
      <header class="topbar">
        <div class="brand">
          <div class="brand-dot"></div>
          <div>
            <h1>Few-Shot PCB Inspection Line</h1>
            <span>Automated visual defect triage &amp; operator recommendations</span>
          </div>
        </div>
        <div class="nav-controls">
          <button id="theme-btn">${theme === "dark" ? "Light theme" : "Dark theme"}</button>
        </div>
      </header>
      <main id="main-slot"></main>
      <footer class="footer-honesty">
        VisA sample images: CC BY 4.0. Highlighted regions and AI recommendations are visual aids; verify defects visually.
      </footer>
    </div>`;

  app.querySelector("#theme-btn")?.addEventListener("click", () => {
    document.documentElement.setAttribute("data-theme", theme === "dark" ? "light" : "dark");
    render();
  });

  const main = app.querySelector<HTMLElement>("#main-slot");
  if (main) simController.mount(main);
}

async function init(): Promise<void> {
  await simController.init();
  render();
}

void init();
