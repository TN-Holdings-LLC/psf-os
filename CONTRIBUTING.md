# Contributing to psf-os

**DRAFT — not in force; to be read by a lawyer before use.** Nothing below is legal advice, and no contribution can be
accepted under it until it is final.

## Contributor licence agreement (draft)

psf-os is released under the GNU Affero General Public License, version 3 only (AGPL-3.0-only). TN Holdings LLC
keeps the option of also offering psf-os under other licence terms later. To keep that option, every contributor
is asked to agree to the following before a contribution is merged:

1. You wrote the contribution yourself, or you have the right to submit it under these terms.
2. You license your contribution to TN Holdings LLC and to every recipient of psf-os under AGPL-3.0-only.
3. In addition, you grant TN Holdings LLC a perpetual, worldwide, non-exclusive, royalty-free, irrevocable licence to
   use, copy, modify and distribute your contribution, and to sublicense it, under other licence terms as well,
   including terms other than AGPL-3.0.
4. You keep the copyright in your contribution; this agreement does not transfer it.
5. You are credited in the CHANGELOG. Papers that use a contribution are discussed case by case.

How to agree (draft): add a line "I agree to the contributor licence agreement in CONTRIBUTING.md at commit <hash>"
to your first pull request.

## Practice

- Code comments in English; line endings LF.
- A change to the checks belongs in psf-verify; a change to psf-os must keep the lab notebook's `reproduce.py` SAME on
  every committed result, or say in the pull request which results it changes and why.
- Contact: love.os.architect@proton.me
