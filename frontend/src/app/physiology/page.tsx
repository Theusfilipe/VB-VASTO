import { ParameterPresetManager } from "@/components/ParameterPresetManager";
import { TopNavigation } from "@/components/TopNavigation";

export default function PhysiologyPage() {
  return (
    <>
      <div className="dashboard-shell">
        <TopNavigation current="physiology" meta={<>Rabbit physiology library</>} />
      </div>
      <ParameterPresetManager kind="physiology" />
    </>
  );
}
