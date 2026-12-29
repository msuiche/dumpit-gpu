/* SPDX-License-Identifier: MIT */
#ifndef DUMPIT_GPU_PROGRESS_H
#define DUMPIT_GPU_PROGRESS_H

void dumpit_progress_header(const char *title);
void dumpit_progress_row(const char *step, const char *status,
			 const char *format, ...);
double dumpit_progress_now(void);

#endif
