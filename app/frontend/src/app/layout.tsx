import type { Metadata } from "next";
import type { ReactNode } from "react";
import { I18nProvider } from "@/lib/i18n";
import { ResearchBanner } from "@/components/ResearchBanner";
import "./globals.css";

export const metadata: Metadata = {
  title: "caafseg — phân đoạn nốt phổi trên CT",
  description: "Công cụ nghiên cứu, không dùng cho chẩn đoán.",
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="vi">
      <body>
        <I18nProvider>
          <ResearchBanner />
          {children}
        </I18nProvider>
      </body>
    </html>
  );
}
