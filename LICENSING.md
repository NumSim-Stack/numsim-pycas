# Licensing and distribution metadata

The existing [LICENSE](LICENSE) contains the GNU General Public License,
version 3. Python distribution metadata references that file; the previous MIT
metadata did not match it. This correction does not change the license text,
add a license grant, or resolve whether particular contributions permit later
GPL versions.

The compiled `numsim_cas._core` extension links NumSim_CAS. Its source revision
is pinned in CMake and in the CI and wheel publishing checkouts. Local builds
can override `NUMSIM_CAS_SOURCE_DIR` or `NUMSIM_CAS_GIT_TAG`; distributors must
review the license and notices of the actual dependency sources they use,
including transitive dependencies. A dependency pin is not a license clearance.

Any future Apache-2.0 licensing change remains pending verification of the
necessary rights and permissions for the covered contributions and dependencies.
No Apache-2.0 grant is made by this metadata correction.
