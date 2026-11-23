import { Suspense } from "react";
import { BrainInspector } from "@/components/BrainInspector";

export const metadata = { title: "Rabbit brain · Adaptive Field" };

async function BrainContent({
  searchParams,
}: {
  searchParams: Promise<{ agent?: string }>;
}) {
  const { agent } = await searchParams;
  return <BrainInspector initialAgent={agent ?? null} />;
}

export default function BrainPage({ searchParams }: { searchParams: Promise<{ agent?: string }> }) {
  return (
    <Suspense fallback={<main className="brain-shell">Loading the rabbit&apos;s brain…</main>}>
      <BrainContent searchParams={searchParams} />
    </Suspense>
  );
}
