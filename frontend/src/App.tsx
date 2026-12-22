import { BrowserRouter, Route, Routes } from "react-router-dom";
import { Layout } from "./components/Layout";
import { DashboardPage } from "./pages/DashboardPage";
import { HistoryPage } from "./pages/HistoryPage";
import { InvestigationResultsPage } from "./pages/InvestigationResultsPage";
import { ModelStatusPage } from "./pages/ModelStatusPage";
import { NewInvestigationPage } from "./pages/NewInvestigationPage";
import { ReportViewerPage } from "./pages/ReportViewerPage";

export function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route element={<Layout />}>
          <Route path="/" element={<DashboardPage />} />
          <Route path="/new" element={<NewInvestigationPage />} />
          <Route path="/history" element={<HistoryPage />} />
          <Route path="/models" element={<ModelStatusPage />} />
          <Route path="/analysis/:analysisId" element={<InvestigationResultsPage />} />
          <Route path="/analysis/:analysisId/report" element={<ReportViewerPage />} />
        </Route>
      </Routes>
    </BrowserRouter>
  );
}

export default App;
