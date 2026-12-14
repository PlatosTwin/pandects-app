const TRANSACTION_CHARTS_KEY = "pandects.transactionCharts";

/**
 * Transaction structure charts are off by default. A build with
 * VITE_TRANSACTION_CHARTS=1 turns them on, and so does one browser after
 * `localStorage.setItem("pandects.transactionCharts", "1")`. The backend has
 * its own switch (TRANSACTION_CHARTS_ENABLED); with it off the endpoint does
 * not exist and nothing is shown.
 */
export function isTransactionChartsEnabled(): boolean {
  if (import.meta.env.VITE_TRANSACTION_CHARTS === "1") return true;
  try {
    return window.localStorage.getItem(TRANSACTION_CHARTS_KEY) === "1";
  } catch {
    return false;
  }
}

export function transactionStructureHref(agreementUuid: string): string {
  return `/agreements/${encodeURIComponent(agreementUuid)}/transaction-structure`;
}
