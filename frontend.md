# Glassy Lunar — Design System

## 1. Design Philosophy

Glassy Lunar is a sophisticated, dark-themed visual identity inspired by lunar environments, translucent glass surfaces, and minimalist luxury interfaces.

The design should feel:
- Elegant and futuristic.
- Minimal and distraction-free.
- Academically sophisticated.
- Consistent across all application pages.
- Visually rich without unnecessary decoration.

The interface should use dark charcoal backgrounds, translucent glass cards, subtle silver borders, pearl-white buttons, and restrained lavender accents.

---

## 2. Color Palette

### Primary Colors

| Color Name | Hex Code | Usage |
|---|---|---|
| Lunar Black | `#101116` | Main application background |
| Obsidian | `#171920` | Sidebar, navigation, header |
| Smoked Glass | `#1D2029` | Cards, panels, containers |
| Elevated Glass | `#222630` | Hover states and elevated surfaces |
| Silver Border | `#353944` | Borders and separators |
| Pearl White | `#E9E7F0` | Primary buttons and highlights |
| Moon Silver | `#B8BAC8` | Secondary text |
| Lunar Lavender | `#A99BCB` | Subtle accent and active states |
| Muted Slate | `#777D8C` | Muted text and metadata |

### Semantic Colors

| Purpose | Hex Code |
|---|---|
| Success | `#88B7A5` |
| Warning | `#D6AD7A` |
| Error | `#C9828C` |
| Information | `#8FAFCB` |

---

## 3. Background & Surfaces

### Main Background
- Use `#101116` as the global page background.
- Maintain a consistent dark environment across all routes.
- Avoid unnecessary background patterns.
- Do not use bright gradients or colorful background effects.

### Glass Cards
- Use translucent charcoal surfaces.
- Apply subtle silver borders.
- Maintain sufficient contrast between cards and backgrounds.
- Use restrained transparency and backdrop blur where supported.
- Avoid excessive shadows.

Suggested CSS:

```css
.glass-card {
  background: rgba(29, 32, 41, 0.82);
  border: 1px solid rgba(184, 186, 200, 0.13);
  backdrop-filter: blur(16px);
  -webkit-backdrop-filter: blur(16px);
  border-radius: 14px;
}
```

---

## 4. Buttons

### Primary Button
- Background: `#E9E7F0`
- Text: `#171920`
- Border: None or very subtle.
- Rounded corners: 10–12px.
- No glow or box-shadow.

### Secondary Button
- Background: `#222630`
- Text: `#D8D7E0`
- Border: `1px solid #353944`

### Ghost Button
- Transparent background.
- Muted silver text.
- Subtle hover background.

All buttons should have consistent heights, padding, typography, and interaction states.

---

## 5. Typography

Use clean, modern sans-serif typography.

Recommended fonts:
- Inter
- Geist
- Plus Jakarta Sans

Typography guidelines:
- Page titles: Bold, pearl white.
- Section headings: Semibold.
- Body text: Regular, light silver.
- Metadata: Smaller muted slate.
- Numbers and analytics: Clear and highly readable.

Avoid excessive font weights and decorative typography.

---

## 6. Borders, Shadows & Effects

### Borders
- Use thin, subtle silver borders.
- Default border: `rgba(184, 186, 200, 0.13)`.
- Active border: `rgba(169, 155, 203, 0.45)`.

### Shadows
- Avoid unnecessary shadows.
- Do not use glowing shadows.
- Do not add colored shadows to buttons or cards.

### Hover Effects
- Slightly brighten the surface.
- Adjust border opacity subtly.
- Use smooth transitions.
- Avoid flickering, pulsing, or distracting animations.

---

## 7. Navigation & Layout

### Sidebar
- Background: `#171920`.
- Subtle right border.
- Clear active navigation indicator.
- Consistent icon sizes.
- Compact spacing.
- Smooth toggle and collapse behavior.

### Header
- Dark, consistent background.
- Thin bottom border.
- Minimal controls and user profile section.

### Main Content
- Consistent maximum width.
- Predictable horizontal spacing.
- Responsive layouts.
- Reusable page containers and components.

Navigation and shared application elements should remain mounted while page content changes. Avoid unnecessary full-page reloads.

---

## 8. Component Design

Apply the same design language to:
- Dashboard cards.
- Analytics charts.
- Search fields.
- Dropdown menus.
- Modals.
- Tables.
- Forms.
- Profile sections.
- Notifications.
- Loading indicators.
- Empty states.

All components must follow the same spacing, color, border, radius, and typography system.

---

## 9. Animation & Interaction

- Use subtle transitions between states.
- Prefer 150–250ms transitions.
- Avoid excessive motion.
- No flashing or flickering.
- No glowing effects.
- Preserve interface stability during loading.
- Keep navigation and page layout persistent.

---

## 10. Responsive Design

The design must work consistently across:
- Desktop.
- Laptop.
- Tablet.
- Mobile.

Cards, navigation, tables, and forms must adapt to smaller screens without breaking the visual hierarchy.

---

## 11. Strict Design Rules

1. Never introduce random accent colors.
2. Never use neon or overly saturated colors.
3. Never add glowing buttons, text, or borders.
4. Never use unnecessary box-shadows.
5. Never mix unrelated design systems.
6. Maintain consistent card styling throughout the application.
7. Keep the interface compact, clean, and professional.
8. Use pearl-white primary actions instead of bright colored buttons.
9. Use lavender sparingly.
10. Preserve the Glassy Lunar identity across every page and component.

---

## Final Design Identity

**Theme:** Glassy Lunar

**Visual Character:** Dark, translucent, elegant, futuristic, minimal.

**Primary Background:** `#101116`

**Primary Surface:** `#1D2029`

**Primary Accent:** `#A99BCB`

**Primary Button:** `#E9E7F0`

**Primary Text:** `#E9E7F0`

**Design Principle:** Sophistication through restraint. Every visual element should have a purpose.