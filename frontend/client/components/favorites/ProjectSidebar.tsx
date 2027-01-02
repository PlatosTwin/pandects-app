import { useDroppable } from "@dnd-kit/core";
import { useQueryClient } from "@tanstack/react-query";
import { useRef, useState } from "react";
import { ChevronDown, Folder, Pencil, Plus, Trash2 } from "lucide-react";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { FocusableButton } from "@/components/ui/focusable-button";
import {
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
} from "@/components/ui/collapsible";
import { Input } from "@/components/ui/input";
import { ColorPicker } from "@/components/favorites/ColorPicker";
import { ConfirmDeleteDialog } from "@/components/favorites/ConfirmDeleteDialog";
import { TagSwatch } from "@/components/favorites/TagPill";
import { useFavorites } from "@/contexts/FavoritesContext";
import { CatalogStatus } from "./CatalogStatus";
import { refreshSavedIfGone } from "./refresh-saved";
import { restoreFocus } from "@/lib/restore-focus";
import { changedLabel, isNameSubmitKey, MAX_PROJECT_NAME_LENGTH } from "./helpers";
import { useToast } from "@/hooks/use-toast";
import { errorMessage, isApiError } from "@/lib/api/client";
import { useMediaQuery } from "@/hooks/use-media-query";
import { type FavoriteProject, type TagColor } from "@/lib/favorites-api";

function ProjectDropButton({
  project,
  active,
  count,
  onSelect,
}: {
  project: FavoriteProject;
  active: boolean;
  count: number;
  onSelect: (projectId: string) => void;
}) {
  const { isOver, setNodeRef } = useDroppable({
    id: `project:${project.id}`,
    data: { projectId: project.id },
  });
  return (
    <button
      ref={setNodeRef}
      type="button"
      onClick={() => onSelect(project.id)}
      aria-pressed={active}
      className={`flex w-full min-w-0 items-center justify-between gap-2 rounded-md px-2.5 py-2 text-left text-sm lg:px-2 transition-colors focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring ${
        active
          ? "bg-primary/10 text-primary"
          : "hover:bg-muted"
      } ${isOver ? "ring-2 ring-primary ring-offset-1 ring-offset-background" : ""}`}
    >
      <span className="flex min-w-0 items-center gap-2">
        <TagSwatch color={project.color} className="h-3 w-3 shrink-0" />
        <span title={project.name} className="line-clamp-3 font-medium wrap-anywhere">{project.name}</span>
      </span>
      <Badge variant="muted" className="px-1.5 text-xs tabular-nums">
        {count}
      </Badge>
    </button>
  );
}

export function ProjectSidebar({
  projects,
  activeProjectId,
  projectCounts,
  total,
  onSelectProject,
  onProjectCreated,
  onProjectDeleted,
}: {
  projects: FavoriteProject[];
  activeProjectId: string | null;
  projectCounts: Record<string, number>;
  total: number;
  onSelectProject: (projectId: string | null) => void;
  onProjectCreated: (project: FavoriteProject) => void;
  onProjectDeleted: (projectId: string, reassignProjectId: string) => void;
}) {
  const { toast } = useToast();
  const client = useQueryClient();
  const { createProject, updateProject, removeProject, projectCatalog } = useFavorites();
  const [newName, setNewName] = useState("");
  const [newColor, setNewColor] = useState<TagColor>("blue");
  const [editing, setEditing] = useState<FavoriteProject | null>(null);
  const [draftName, setDraftName] = useState("");
  const [draftColor, setDraftColor] = useState<TagColor>("blue");
  const [busy, setBusy] = useState(false);
  const stacked = useMediaQuery("(max-width: 1023px)");
  const [expanded, setOpen] = useState<boolean>();
  const open = expanded ?? !stacked;
  const [deleting, setDeleting] = useState<string | null>(null);
  // Another device can remove either project while the dialog is open. The dialog
  // names the destination that is left, or closes.
  const deletingProject = projects.find(({ id }) => id === deleting);
  const destination = projects.find(({ id }) => id !== deleting);
  const pendingDelete = deletingProject && destination ? { project: deletingProject, target: destination } : null;

  const allProjects = useRef<HTMLButtonElement>(null);

  const beginEdit = (project: FavoriteProject) => {
    setEditing(project);
    setDraftName(project.name);
    setDraftColor(project.color);
  };

  const cancelEdit = () => {
    if (editing) restoreFocus(() => document.getElementById(`edit-${editing.id}`));
    setEditing(null);
    setDraftName("");
    setDraftColor("blue");
  };

  const handleCreate = async () => {
    const name = newName.trim();
    if (!name) return;
    setBusy(true);
    try {
      const project = await createProject(name, newColor);
      onProjectCreated(project);
      setNewName("");
      setNewColor("blue");
    } catch (error) {
      // The project can exist although its answer was lost. Show it before a second try.
      if (isApiError(error) && error.isNetworkError) void projectCatalog.refetch();
      toast({ title: "Couldn't create project", description: errorMessage(error, "Please try again."), variant: "destructive" });
    } finally {
      setBusy(false);
    }
  };

  const handleSave = async () => {
    const name = draftName.trim();
    if (!name || !editing) return;
    const patch = changedLabel(editing, { name, color: draftColor });
    if (!Object.keys(patch).length) return cancelEdit();
    setBusy(true);
    try {
      await updateProject(editing.id, patch);
      cancelEdit();
    } catch (error) {
      refreshSavedIfGone(client, error);
      toast({ title: "Couldn't update project", description: errorMessage(error, "Please try again."), variant: "destructive" });
    } finally {
      setBusy(false);
    }
  };

  const requestDelete = (project: FavoriteProject) => {
    if (projects.length < 2) {
      toast({
        title: "Create another project first",
        description:
          "Favorites need a destination before this project can be deleted.",
        variant: "destructive",
      });
      return;
    }
    setDeleting(project.id);
  };

  const handleConfirmDelete = async () => {
    if (!pendingDelete) return;
    const { project, target } = pendingDelete;
    setBusy(true);
    try {
      const result = await removeProject(project.id, target.id);
      onProjectDeleted(project.id, result.reassigned_to_project_id);
      if (activeProjectId === project.id) {
        onSelectProject(result.reassigned_to_project_id);
      }
      setDeleting(null);
    } catch (error) {
      refreshSavedIfGone(client, error);
      toast({ title: "Couldn't delete project", description: errorMessage(error, "Please try again."), variant: "destructive" });
    } finally {
      setBusy(false);
    }
  };

  return (
    <aside className="min-w-0 self-start border-b border-border bg-muted/50 p-3 lg:bg-transparent lg:px-0">
      <Collapsible open={open} onOpenChange={setOpen}>
        <div className="flex items-center justify-between gap-2">
          <h2 className="flex items-center gap-1.5 text-base font-semibold tracking-tight text-foreground">
            <Folder className="h-3.5 w-3.5" aria-hidden="true" />
            Projects
          </h2>
          <div className="flex items-center gap-1">
            {projects.length > 0 && <Badge variant="secondary">{projects.length}</Badge>}
            <CollapsibleTrigger asChild>
              <Button
                type="button"
                variant="ghost"
                size="icon"
                className="h-11 w-11 sm:h-7 sm:w-7"
                aria-label={open ? "Collapse projects" : "Expand projects"}
              >
                <ChevronDown
                  className={`h-3.5 w-3.5 transition-transform ${open ? "rotate-180" : ""}`}
                  aria-hidden="true"
                />
              </Button>
            </CollapsibleTrigger>
          </div>
        </div>

        <CatalogStatus name="projects" />
        <CollapsibleContent className="mt-3 space-y-3">
          <div className="space-y-1.5">
            <button
              type="button"
              ref={allProjects}
              onClick={() => onSelectProject(null)}
              aria-pressed={activeProjectId === null}
              className={`flex w-full items-center justify-between gap-2 rounded-md px-2.5 py-2 text-left text-sm lg:px-2 transition-colors focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring ${
                activeProjectId === null
                  ? "bg-primary/10 text-primary"
                  : "hover:bg-muted"
              }`}
            >
              <span className="font-medium">All projects</span>
              <Badge variant="muted" className="px-1.5 text-xs tabular-nums">
                {total}
              </Badge>
            </button>
            {projects.map((project) => (
              <div key={project.id} className="rounded-md">
                {editing?.id === project.id ? (
                  <div className="space-y-2 rounded-md border p-2">
                    <Input
                      aria-label={`Project name for ${project.name}`}
                      value={draftName}
                      maxLength={MAX_PROJECT_NAME_LENGTH}
                      onChange={(e) => setDraftName(e.target.value)}
                      onKeyDown={(e) => {
                        if (isNameSubmitKey(e) && !busy) {
                          e.preventDefault();
                          void handleSave();
                        }
                      }}
                      className="h-11 text-sm sm:h-8"
                      autoFocus
                    />
                    <div className="flex flex-wrap gap-1.5">
                      <ColorPicker
                        value={draftColor}
                        onChange={setDraftColor}
                      />
                    </div>
                    <div className="flex justify-end gap-1">
                      <Button
                        type="button"
                        variant="ghost"
                        size="sm"
                        className="h-11 px-3 text-xs sm:h-7 sm:px-2"
                        onClick={cancelEdit}
                        disabled={busy}
                      >
                        Cancel
                      </Button>
                      <FocusableButton
                        type="button"
                        size="sm"
                        className="h-11 px-3 text-xs sm:h-7 sm:px-2"
                        onClick={() => void handleSave()}
                        inactive={busy || !draftName.trim()}
                      >
                        Save
                      </FocusableButton>
                    </div>
                  </div>
                ) : (
                  <div className="grid grid-cols-[minmax(0,1fr)_auto] items-center gap-1 lg:gap-0">
                    <ProjectDropButton
                      project={project}
                      active={activeProjectId === project.id}
                      count={projectCounts[project.id] ?? 0}
                      onSelect={onSelectProject}
                    />
                    <div className="flex">
                      <Button
                        type="button"
                        variant="ghost"
                        size="icon"
                        className="h-11 w-11 sm:h-8 sm:w-8"
                        id={`edit-${project.id}`}
                        aria-label={`Edit project ${project.name}`}
                        title={`Edit project ${project.name}`}
                        onClick={() => beginEdit(project)}
                        disabled={busy}
                      >
                        <Pencil className="h-3.5 w-3.5" />
                      </Button>
                      <Button
                        type="button"
                        variant="ghost"
                        size="icon"
                        className="h-11 w-11 text-muted-foreground hover:text-destructive sm:h-8 sm:w-8"
                        aria-label={`Delete project ${project.name}`}
                        title={`Delete project ${project.name}`}
                        onClick={() => requestDelete(project)}
                        disabled={busy}
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </Button>
                    </div>
                  </div>
                )}
              </div>
            ))}
          </div>

          <div className="space-y-2 border-t pt-3">
            <div className="text-xs font-medium text-muted-foreground">
              New project
            </div>
            <Input
              aria-label="New project name"
              value={newName}
              maxLength={MAX_PROJECT_NAME_LENGTH}
              onChange={(e) => setNewName(e.target.value)}
              onKeyDown={(e) => {
                if (isNameSubmitKey(e) && !busy) {
                  e.preventDefault();
                  void handleCreate();
                }
              }}
              placeholder="Project name"
              className="h-11 text-sm sm:h-8"
            />
            <div className="flex flex-wrap gap-1.5 sm:justify-between sm:gap-0">
              <ColorPicker value={newColor} onChange={setNewColor} />
            </div>
            <FocusableButton
              type="button"
              size="sm"
              className="h-11 w-full gap-1.5 sm:h-8"
              onClick={() => void handleCreate()}
              inactive={busy || !newName.trim()}
            >
              <Plus className="h-3.5 w-3.5" aria-hidden="true" />
              Create
            </FocusableButton>
          </div>
        </CollapsibleContent>
      </Collapsible>
      <ConfirmDeleteDialog
        open={pendingDelete !== null}
        onOpenChange={(nextOpen) => {
          if (!nextOpen && !busy) setDeleting(null);
        }}
        title="Delete project?"
        description={
          pendingDelete
            ? `This deletes "${pendingDelete.project.name}" and moves its favorites to "${pendingDelete.target.name}".`
            : ""
        }
        confirmLabel="Delete project"
        pending={busy}
        onConfirm={() => void handleConfirmDelete()}
        returnFocus={() => allProjects.current}
      />
    </aside>
  );
}
