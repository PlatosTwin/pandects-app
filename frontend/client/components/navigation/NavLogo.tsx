export function NavLogo({ pandaTarget }: { pandaTarget?: string }) {
  return (
    <span
      aria-hidden="true"
      data-panda-target={pandaTarget}
      className="nav-logo relative z-10 block size-[30px] shrink-0 rounded-lg min-[701px]:size-8 ring-1 ring-border"
    />
  );
}
