
-- https://www.geeksforgeeks.org/making-a-flask-app-using-a-postgresql-database/

CREATE TABLE users (
    id SERIAL PRIMARY KEY,                           -- Auto-incrementing user ID
    username VARCHAR(50) NOT NULL UNIQUE,             -- Unique username, cannot be null
    password VARCHAR(255) NOT NULL,                   -- Password, cannot be null
    email VARCHAR(255) UNIQUE,                        -- Unique email
    role VARCHAR(50) DEFAULT 'user',                  -- User role, default is 'user'
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,   -- Timestamp for when the record was created
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,   -- Timestamp for when the record was last updated
    first_name VARCHAR(50) NOT NULL,                  -- First name of the user
    last_name VARCHAR(50) NOT NULL                    -- Last name of the user
);


CREATE TABLE blog_posts (
  id SERIAL PRIMARY KEY,
  title VARCHAR(255),
  content TEXT NOT NULL,
  author VARCHAR(255),  -- Add author column to store author's name
  date VARCHAR(255),    -- Add date column to store a custom date as text
  image BYTEA,          -- Add image column to store image data in binary format
  created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
  updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
);






-- Generated tables

BEGIN;


CREATE TABLE IF NOT EXISTS public.blog_posts
(
    id serial NOT NULL,
    title character varying(255) COLLATE pg_catalog."default",
    content text COLLATE pg_catalog."default" NOT NULL,
    created_at timestamp with time zone DEFAULT CURRENT_TIMESTAMP,
    updated_at timestamp with time zone DEFAULT CURRENT_TIMESTAMP,
    author character varying(255) COLLATE pg_catalog."default",
    date character varying(255) COLLATE pg_catalog."default",
    image bytea,
    author_id integer,
    CONSTRAINT blog_posts_pkey PRIMARY KEY (id)
);

CREATE TABLE IF NOT EXISTS public.users
(
    id serial NOT NULL,
    username character varying(50) COLLATE pg_catalog."default" NOT NULL,
    password character varying(255) COLLATE pg_catalog."default" NOT NULL,
    email character varying(255) COLLATE pg_catalog."default",
    role character varying(50) COLLATE pg_catalog."default" DEFAULT 'user'::character varying,
    created_at timestamp without time zone DEFAULT CURRENT_TIMESTAMP,
    updated_at timestamp without time zone DEFAULT CURRENT_TIMESTAMP,
    first_name character varying(50) COLLATE pg_catalog."default",
    last_name character varying(50) COLLATE pg_catalog."default",
    CONSTRAINT users_pkey PRIMARY KEY (id),
    CONSTRAINT users_email_key UNIQUE (email),
    CONSTRAINT users_username_key UNIQUE (username)
);

ALTER TABLE IF EXISTS public.blog_posts
    ADD CONSTRAINT fk_author FOREIGN KEY (author_id)
    REFERENCES public.users (id) MATCH SIMPLE
    ON UPDATE NO ACTION
    ON DELETE SET NULL;

END;