import type { FC } from "react";
import type { Workspace } from "../store";

export interface DockTab {
  id: string;
  label: string;
  C: FC;
}

/** A workspace fills the shell's slots. Scene is effect-only: it pushes content into the shared viewport. */
export interface WorkspaceDef {
  id: Workspace;
  label: string;
  needsProject: boolean;
  Page?: FC; // replaces the viewport
  Outline?: FC;
  outlineTitle?: string;
  Inspector?: FC;
  inspectorTitle?: string;
  Tools?: FC;
  Scene?: FC;
  docks?: DockTab[];
}
