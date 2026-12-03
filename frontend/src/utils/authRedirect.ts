import type { UserRole } from '../types/auth';

export const getRoleDashboard = (role?: UserRole): string => {
  if (role === 'company') return '/company/dashboard';
  return '/student/dashboard';
};
