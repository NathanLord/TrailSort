// src/stores/auth.js
import { defineStore } from 'pinia';
import { ref, computed, watch } from 'vue';

export const useAuthStore = defineStore('auth', () => {
    const token = ref(localStorage.getItem('token') || null);
    const user = ref(JSON.parse(localStorage.getItem('user')) || null);


    const isAuthenticated = computed(() => !!token.value);
    const role = computed(() => user.value?.role || '');

    
    const setToken = (newToken) => {
        token.value = newToken;
        localStorage.setItem('token', newToken);  // Store token in localStorage
    };


    // Set user data (including first_name, last_name, and role)
    const setUser = (userData) => {
        user.value = userData;
        localStorage.setItem('user', JSON.stringify(userData)); // Store user in localStorage
        localStorage.setItem('role', userData.role); // Store role separately for easy access
    };

    const logout = () => {
        token.value = null;
        user.value = null;
        localStorage.removeItem('token');
        localStorage.removeItem('user');
    };

    //return { token, user, firstName, lastName, isAuthenticated, setToken, setUser, setUserDetails, logout };
    return { token, user, role, isAuthenticated, setToken, setUser, logout };
});
