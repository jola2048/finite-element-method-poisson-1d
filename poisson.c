#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <gsl/gsl_linalg.h>
#include <gsl/gsl_matrix.h>
#include <gsl/gsl_vector.h>
#include "nrutil.h"

typedef struct hip_D {
    double a, b;
    double ua, ub;
    int N;
    double h;
    double *x;
    double *theta_vals;
    double *s_vals;
    double *f_vals;
    gsl_matrix *R;
    gsl_vector *Q;
    gsl_vector *lambda;
} HIP_D;

void inicjalizuj_dane(HIP_D *s);
void wyznacz_uklad_MES(HIP_D *s);
void rozwiaz_i_zapisz(HIP_D *s);
void zwolnij_pamiec(HIP_D *s);

double theta_fun(double x) { return 1.0;}
double s_fun(double x){return 0.0; }
double f_fun(double x) {return x;}
double dokladne_rozwiazanie(double x) { return -(x*x*x)/6.0 + x/6.0;}  // mam w zeszycie obliczenia

int main(void) {
    HIP_D s;
    inicjalizuj_dane(&s);
    wyznacz_uklad_MES(&s);
    rozwiaz_i_zapisz(&s);
    zwolnij_pamiec(&s);
    return 0;
}

void inicjalizuj_dane(HIP_D *s) {
    s->a =0.0; s->b =1.0;
    s->ua =0.0; s->ub =0.0;
    s->N =10;
    s->h =(s->b - s->a) / (s->N + 1);
    s->x =dvector(0, s->N + 1);
    
    s->theta_vals=dvector(0, s->N + 1);
    s->s_vals=dvector(0, s->N + 1);
    s->f_vals=dvector(0, s->N + 1);
    for (int i = 0; i <=s->N + 1; i++) {
        s->x[i] = s->a + i* s->h;
        s->theta_vals[i]= theta_fun(s->x[i]);
        s->s_vals[i]= s_fun(s->x[i]);
        s->f_vals[i]= f_fun(s->x[i]);
    }
    // macierzz R i wektor Q i wektor LAMBDA .............
    s->R=gsl_matrix_calloc(s->N, s->N);
    s->Q=gsl_vector_calloc(s->N);
    s->lambda=gsl_vector_calloc(s->N);    // wektor lambd (moich szukanych)
}

void wyznacz_uklad_MES(HIP_D *s) {
    double h = s->h;
    gsl_matrix_set_zero(s->R);
    gsl_vector_set_zero(s->Q);
    for (int k = 1; k <= s->N + 1; k++) {
        int nodes[2] = {k - 1, k}; 

        for (int j_idx = 0; j_idx < 2; j_idx++) {
            int j = nodes[j_idx];
            
            if (j >= 1 && j <= s->N) {
                double q_f_contribution = 0;
                for (int m_idx = 0; m_idx < 2; m_idx++) {
                    int m = nodes[m_idx];
                    double c_mj = (j == m) ? (h / 3.0) : (h / 6.0);
                    q_f_contribution += s->f_vals[m] * c_mj;
                }
                double current_q = gsl_vector_get(s->Q, j - 1);
                gsl_vector_set(s->Q, j - 1, current_q + q_f_contribution);

                for (int i_idx = 0; i_idx < 2; i_idx++) {
                    int i= nodes[i_idx];
                    double r_mij = 0;
                    for (int m_idx= 0; m_idx < 2; m_idx++) {
                        int m= nodes[m_idx];
                        double c_tilde_mij= (i==j) ? (1.0 / (2.0 * h)) : (-1.0 / (2.0 * h));
                        double c_mass_mij = (i==j && i == m) ? (h / 4.0) : (h / 12.0);
                        r_mij += s->theta_vals[m] * c_tilde_mij + s->s_vals[m] * c_mass_mij;
                    }

                    if (i >= 1 && i <= s->N) {
                        double current_R = gsl_matrix_get(s->R, j - 1, i - 1);
                        gsl_matrix_set(s->R, j - 1, i - 1, current_R + r_mij);
                    } else {
                        double u_bound=(i == 0) ? s->ua : s->ub;
                        double current_q_val = gsl_vector_get(s->Q, j - 1);
                        gsl_vector_set(s->Q, j - 1, current_q_val - u_bound * r_mij);
                    }
                }
            }
        }
    }
}


void rozwiaz_i_zapisz(HIP_D *s) {
    int signum;
    gsl_permutation *p = gsl_permutation_alloc(s->N);
    gsl_linalg_LU_decomp(s->R, p, &signum);
    gsl_linalg_LU_solve(s->R, p, s->Q, s->lambda);
    printf("x \t u_MES \t \t u_exact \t blad\n");
    for (int i = 0; i <= s->N + 1; i++) {
        double x_val = s->x[i];
        double u_mes;
        if (i == 0) u_mes = s->ua;
        else if (i == s->N + 1) u_mes = s->ub;
        else u_mes = gsl_vector_get(s->lambda, i - 1);
        double u_ex = dokladne_rozwiazanie(x_val);
        printf("%.2f \t %.5f \t %.5f \t %.2e\n", x_val, u_mes, u_ex, fabs(u_mes - u_ex));
    }
    gsl_permutation_free(p);
}

void zwolnij_pamiec(HIP_D *s) {
    free_dvector(s->x, 0, s->N + 1);
    free_dvector(s->theta_vals, 0, s->N + 1);
    free_dvector(s->s_vals, 0, s->N + 1);
    free_dvector(s->f_vals, 0, s->N + 1);
    gsl_matrix_free(s->R);
    gsl_vector_free(s->Q);
    gsl_vector_free(s->lambda);
}