export function NavLogo({ pandaTarget }: { pandaTarget?: string }) {
  return (
    <span
      aria-hidden="true"
      data-panda-target={pandaTarget}
      className="nav-logo"
    />
  );
}
