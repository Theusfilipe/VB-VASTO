import { ParameterPresetManager } from "@/components/ParameterPresetManager";
import { TopNavigation } from "@/components/TopNavigation";

export default function BrainSettingsPage() {
  return (
    <>
      <div className="dashboard-shell">
        <TopNavigation current="brain-settings" meta={<>Brain &amp; training library</>} />
      </div>
      <ParameterPresetManager kind="brain" />
    </>
  );
}
